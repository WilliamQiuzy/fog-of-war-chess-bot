"""What is replaying the archive worth?  A book over a player's own information states (hist-build.py keys):
at a state that occurred in earlier games, play the move whose games went best.  Since the opponent's moves
depend only on what it was shown, a later game that happens to follow the book is a fair sample of playing
it, so the book is scored on held-out games by walking their tree: where the book names a move, only the
games that played it continue; where nobody did, the node counts as it went (no gain claimed).
    PYTHONPATH=<this folder> python hist-book.py HIST_DIR CUT [FLOOR] [MIN_N] [MARGIN] [SHRINK]
CUT: ISO time; games before it build the book, games from it on score it.  The seat is every side whose
opponent is rated FLOOR (1700) or more.  A game's result is counted against what the two team versions'
strengths predict (fitted here on all the games), so a line is not good merely because strong teams play it.
One-off analysis code."""
import importlib, sys
from collections import defaultdict

import numpy as np

import os

hl = importlib.import_module("hist-load")
sys.setrecursionlimit(10000)
MIN_FOLLOW = int(os.environ.get("MIN_FOLLOW", 1))   # held-out games that must have played a book move for it to count as checked


def strengths(games, rating, teams, least=40, ridge=2.0, rounds=3000):
    """Expected score of White in every game: a logistic model with one strength per team version (those
    with fewer than `least` games share their team's), pulled towards the team's rating, plus White's edge."""
    unit_w = games["white_team"] * 1000 + games["white_version"]
    unit_b = games["black_team"] * 1000 + games["black_version"]
    ids, counts = np.unique(np.r_[unit_w, unit_b], return_counts=True)
    small = set(ids[counts < least].tolist())
    unit_w = np.asarray([u if u not in small else (u // 1000) * 1000 + 999 for u in unit_w.tolist()])
    unit_b = np.asarray([u if u not in small else (u // 1000) * 1000 + 999 for u in unit_b.tolist()])
    ids, inverse = np.unique(np.r_[unit_w, unit_b], return_inverse=True)
    w, b = inverse[:len(unit_w)], inverse[len(unit_w):]
    base = np.asarray([(rating.get(teams[u // 1000], 1500.0) - 1500.0) / 400.0 * np.log(10.0) for u in ids.tolist()])
    y = games["result"] / 2.0
    delta, edge = np.zeros(len(ids)), 0.0
    m_d, v_d, m_e, v_e = np.zeros(len(ids)), np.zeros(len(ids)), 0.0, 0.0
    for t in range(1, rounds + 1):
        p = 1.0 / (1.0 + np.exp(-(base[w] + delta[w] - base[b] - delta[b] + edge)))
        err = y - p
        g_d = np.bincount(w, weights=err, minlength=len(ids)) - np.bincount(b, weights=err, minlength=len(ids)) - ridge * delta
        g_e = err.sum()
        for name in ("d", "e"):
            g = g_d if name == "d" else g_e
            m = (m_d if name == "d" else m_e) * 0.9 + 0.1 * g
            v = (v_d if name == "d" else v_e) * 0.999 + 0.001 * g * g
            step = 0.02 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-9)
            if name == "d":
                m_d, v_d, delta = m, v, delta + step
            else:
                m_e, v_e, edge = m, v, edge + step
    p = 1.0 / (1.0 + np.exp(-(base[w] + delta[w] - base[b] - delta[b] + edge)))
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
    print(f"strength model: {len(ids)} units, White's edge {edge:+.3f} log-odds, log loss {loss:.4f} (ratings alone would be fitted with delta = 0)")
    return p


class Seat:
    """The seat's decisions in game order, per game: keys, moves, and the game's result against expectation."""

    def __init__(self, dec, mask):
        order = np.flatnonzero(mask)
        order = order[np.lexsort((dec["ply"][order], dec["white"][order], dec["game"][order]))]
        run = dec["game"][order] * 2 + dec["white"][order]
        starts = np.r_[0, np.flatnonzero(run[1:] != run[:-1]) + 1, len(order)]
        self.keys = [dec["key"][order[a:b]] for a, b in zip(starts[:-1], starts[1:])]
        self.moves = [dec["move"][order[a:b]] for a, b in zip(starts[:-1], starts[1:])]
        first = order[starts[:-1]]
        self.residual = dec["residual"][first]
        self.score = dec["score"][first]
        self.white = dec["white"][first]
        self.opponent = dec["opp_team"][first]
        self.team = dec["team"][first]
        self.game = dec["game"][first]


def build_book(dec, mask, least, margin, shrink):
    """key -> (move, shrunk mean result against expectation, games) for the states where some move played at
    least `least` times did better than expected by `margin` after shrinking towards zero."""
    rows = np.flatnonzero(mask)
    mix = dec["key"][rows] ^ (dec["move"][rows].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
    cells, first, inverse, count = np.unique(mix, return_index=True, return_inverse=True, return_counts=True)
    total = np.bincount(inverse, weights=dec["residual"][rows], minlength=len(cells))
    keep = np.flatnonzero(count >= least)
    value = total[keep] / (count[keep] + shrink)
    book = {}
    for i, v in zip(keep.tolist(), value.tolist()):
        if v < margin:
            continue
        row = rows[first[i]]
        key = int(dec["key"][row])
        if key not in book or v > book[key][1]:
            book[key] = (int(dec["move"][row]), v, int(count[i]))
    return book


def walk(seat, book, games, depth=0):
    """Value of following the book from a node of the held-out tree.  `games` all stand at the same state at
    their `depth`-th decision.  Returns (value, share of the mass that follows at least one checked book move
    from here on, checked book moves along the way, share that meets a book move nobody played, share of the
    mass whose game ends while still on checked book moves and is won)."""
    if len(games) == 1 and MIN_FOLLOW > 1:
        return float(seat.residual[games[0]]), 0.0, 0.0, 0.0, 0.0
    if len(games) == 1:  # one game left: it counts as it went; only the book-move statistics need the walk
        g = games[0]
        recs, last = 0, False
        for key, move in zip(seat.keys[g][depth:].tolist(), seat.moves[g][depth:].tolist()):
            named = book.get(key)
            last = named is not None and named[0] == move
            if named is not None and not last:
                return float(seat.residual[g]), float(recs > 0), float(recs), 1.0, 0.0
            recs += last
        return float(seat.residual[g]), float(recs > 0), float(recs), 0.0, float(last and seat.score[g] == 1.0)
    named = book.get(int(seat.keys[games[0]][depth]))
    hit = 0.0
    if named is not None:
        follow = [g for g in games if int(seat.moves[g][depth]) == named[0]]
        if len(follow) < MIN_FOLLOW:
            return float(np.mean(seat.residual[games])), 0.0, 0.0, 1.0, 0.0
        games, hit = follow, 1.0
    groups, over = defaultdict(list), []
    for g in games:
        if depth + 1 < len(seat.keys[g]):
            groups[int(seat.keys[g][depth + 1])].append(g)
        else:
            over.append(g)
    n = float(len(games))
    value = float(seat.residual[over].sum()) if over else 0.0
    any_hit = recs = missing = 0.0
    forced = float((seat.score[over] == 1.0).sum()) if (over and hit) else 0.0
    for group in groups.values():
        v, a, r, m, f = walk(seat, book, group, depth + 1)
        k = len(group)
        value += k * v; any_hit += k * a; recs += k * r; missing += k * m; forced += k * f
    return value / n, (1.0 if hit else any_hit / n), hit + recs / n, missing / n, forced / n


def score(seat, book, chosen, label):
    if len(chosen) < 20:
        return None
    by_root = defaultdict(list)
    for g in chosen:
        by_root[int(seat.keys[g][0])].append(g)
    total = np.zeros(5)
    for group in by_root.values():
        total += len(group) * np.asarray(walk(seat, book, group))
    total /= len(chosen)
    base = float(np.mean(seat.residual[chosen]))
    print(f"   {label:34s} {len(chosen):6d} games: as played {base:+.4f}; with the book {total[0]:+.4f} (gain {total[0] - base:+.4f}); "
          f"mass on a checked book move {total[1]:.3f}, book moves a game {total[2]:.2f}, unchecked {total[3]:.3f}, won inside the book {total[4]:.3f}")
    return total[0] - base, total


if __name__ == "__main__":
    folder, cut = sys.argv[1], sys.argv[2]
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 1700.0
    least = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
    shrink = float(sys.argv[6]) if len(sys.argv) > 6 else 10.0
    dec, games, teams = hl.load(folder)
    rating = hl.ratings()
    expected_white = strengths(games, rating, teams)
    white_residual = games["result"] / 2.0 - expected_white
    dec["residual"] = np.where(dec["white"], white_residual[dec["game"]], -white_residual[dec["game"]])
    team_rating = np.asarray([rating.get(name, 0.0) for name in teams])
    seat_rows = team_rating[dec["opp_team"]] >= floor
    early = games["created"][dec["game"]] < cut
    book = build_book(dec, seat_rows & early, least, margin, shrink)
    print(f"book from {int((games['created'] < cut).sum())} games before {cut}: {len(book)} states with a move (at least {least} games, "
          f"{margin:+.2f} after shrinking by {shrink:g})")
    depth_of = defaultdict(int)
    held = Seat(dec, seat_rows & ~early)
    print(f"held out: {len(held.keys)} seats in games from {cut}")
    everyone = list(range(len(held.keys)))
    print("all opponents rated %d+:" % floor)
    for label, pick in (("White", [g for g in everyone if held.white[g]]), ("Black", [g for g in everyone if not held.white[g]]), ("both", everyone)):
        score(held, book, pick, label)
    # every held-out decision made at a book state: the games that played the book's move against the others,
    # and among the first, whether the seat's own team had played that move there in the games behind the book
    # (its own habit continuing) or not (the line carried over to another team)
    source = np.flatnonzero(seat_rows & early)
    source = source[np.isin(dec["key"][source], np.fromiter(book.keys(), dtype=np.uint64, count=len(book)))]
    behind = defaultdict(set)
    for key, move, team in zip(dec["key"][source].tolist(), dec["move"][source].tolist(), dec["team"][source].tolist()):
        if book[key][0] == move:
            behind[key].add(team)
    rng = np.random.default_rng(5)

    def summary(gs):
        f = np.asarray(gs)
        ids = np.unique(f)
        weight = np.bincount(np.searchsorted(ids, f), minlength=len(ids)).astype(float)
        res = held.residual[ids]
        draws = [np.average(res[pick], weights=weight[pick]) for pick in rng.integers(0, len(ids), size=(1000, len(ids)))]
        return f"{len(f)} decisions in {len(ids)} games, result against expectation {np.average(res, weights=weight):+.4f} ({np.percentile(draws, 2.5):+.4f} to {np.percentile(draws, 97.5):+.4f})"

    for label, colour in (("White", True), ("Black", False), ("both", None)):
        own, new, other = [], [], []
        for g in everyone:
            if colour is not None and bool(held.white[g]) != colour:
                continue
            for key, move in zip(held.keys[g].tolist(), held.moves[g].tolist()):
                named = book.get(key)
                if named is not None:
                    (other if named[0] != move else own if int(held.team[g]) in behind[key] else new).append(g)
        if min(len(own), len(new), len(other)) < 20:
            continue
        print(f"   at book states, {label}: book move by a team that had played it there: {summary(own)}")
        print(f"   at book states, {label}: book move by a team new to it: {summary(new)}")
        print(f"   at book states, {label}: another move: {summary(other)}")
    print("by opponent (both colours), strongest first:")
    order = sorted(set(held.opponent.tolist()), key=lambda t: -team_rating[t])
    for t in order:
        score(held, book, [g for g in everyone if held.opponent[g] == t], f"{teams[t][:24]} ({team_rating[t]:.0f})")
    print("by the seat's own rating:")
    for low, high in ((0, 1700), (1700, 1850), (1850, 1950), (1950, 3000)):
        score(held, book, [g for g in everyone if low <= team_rating[held.team[g]] < high], f"seat rated {low}-{high}")
