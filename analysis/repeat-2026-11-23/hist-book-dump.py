"""The book of hist-book.py, spelled out: its states with the most held-out games, each with the seat's own
moves so far, the move the book names, how the move did in the games that built the book, and how the
held-out games that reached the state did with and without it (and who played it, against whom).
    PYTHONPATH=<this folder> python hist-book-dump.py HIST_DIR CUT [FLOOR] [MIN_N] [MARGIN] [SHRINK] [ROWS]
One-off analysis code."""
import importlib, sys
from collections import Counter, defaultdict

import chess
import numpy as np

hl = importlib.import_module("hist-load")
hb = importlib.import_module("hist-book")


def uci(code):
    move, promo = divmod(int(code), 8)
    return chess.Move(move // 64, move % 64, promo or None).uci()


if __name__ == "__main__":
    folder, cut = sys.argv[1], sys.argv[2]
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 1700.0
    least = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    margin = float(sys.argv[5]) if len(sys.argv) > 5 else 0.1
    shrink = float(sys.argv[6]) if len(sys.argv) > 6 else 10.0
    top = int(sys.argv[7]) if len(sys.argv) > 7 else 40
    dec, games, teams = hl.load(folder)
    rating = hl.ratings()
    expected_white = hb.strengths(games, rating, teams)
    white_residual = games["result"] / 2.0 - expected_white
    dec["residual"] = np.where(dec["white"], white_residual[dec["game"]], -white_residual[dec["game"]])
    team_rating = np.asarray([rating.get(name, 0.0) for name in teams])
    seat_rows = team_rating[dec["opp_team"]] >= floor
    early = games["created"][dec["game"]] < cut
    book = hb.build_book(dec, seat_rows & early, least, margin, shrink)
    held = hb.Seat(dec, seat_rows & ~early)
    at = defaultdict(list)          # book state -> (held-out seat, index of the decision)
    for g, keys in enumerate(held.keys):
        for i, key in enumerate(keys.tolist()):
            if key in book:
                at[key].append((g, i))
    print(f"{len(book)} book states, {len(at)} of them reached by held-out games")
    rows = sorted(at.items(), key=lambda kv: -len(kv[1]))[:top]
    for key, visits in rows:
        move, value, count = book[key]
        g0, i0 = visits[0]
        path = " ".join(uci(m) for m in held.moves[g0][:i0].tolist())
        follow = [g for g, i in visits if int(held.moves[g][i]) == move]
        others = [g for g, i in visits if int(held.moves[g][i]) != move]
        def mean(gs, what):
            return float(np.mean(what[gs])) if gs else float("nan")
        seats = Counter(teams[held.team[g]] for g in follow).most_common(3)
        foes = Counter(teams[held.opponent[g]] for g in follow).most_common(4)
        print(f"{'W' if held.white[g0] else 'B'} after [{path}] play {uci(move)}: book {count} games {value:+.2f} | held out {len(visits)} reach it; "
              f"{len(follow)} played it: score {mean(follow, held.score):.2f}, against expectation {mean(follow, held.residual):+.3f}; "
              f"the other {len(others)}: {mean(others, held.score):.2f}, {mean(others, held.residual):+.3f} | by {seats} against {foes}")
