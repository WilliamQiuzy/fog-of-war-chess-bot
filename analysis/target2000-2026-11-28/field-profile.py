#!/usr/bin/env python3
"""How a team's version plays, from public replays: clock use, openings, who wins the first piece.

    field-profile.py TEAM DIR [VERSION] [LATEST_N]
"""
import json, statistics, sys
from collections import Counter
from pathlib import Path

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
BANDS = ((1, 5), (6, 15), (16, 30), (31, 60), (61, 999))
INCREMENT = 2.0


def material(board, white):
    return sum(VALUE[c.lower()] for c in board if c.isalpha() and c.isupper() == white)


def profile(team, folder, version=None, latest=None):
    games = []
    for path in Path(folder).expanduser().glob("*.json"):
        if path.name == "index.json":
            continue
        try:
            replay = json.loads(path.read_text())
        except ValueError:
            continue
        if team not in (replay.get("white"), replay.get("black")) or len(replay.get("frames", [])) < 12:
            continue
        side = "white" if replay["white"] == team else "black"
        if version is not None and replay.get(f"{side}Version") != version:
            continue
        games.append((replay.get("createdAt", ""), side, replay))
    games.sort(key=lambda g: g[0])
    games = games[-latest:] if latest else games
    think = {band: [] for band in BANDS}
    final, points, plies, first, opening, reasons, queen8 = [], {"white": [], "black": []}, [], Counter(), {"white": Counter(), "black": Counter()}, Counter(), []
    for _, side, replay in games:
        white = side == "white"
        index = 0 if white else 1
        frames = replay["frames"]
        own = [i for i in range(1, len(frames)) if (i % 2 == 1) == white]
        for number, i in enumerate(own, 1):
            spent = frames[i - 1]["clocks"][index] - frames[i]["clocks"][index] + INCREMENT
            for band in BANDS:
                if band[0] <= number <= band[1]:
                    think[band].append(spent)
        final.append(frames[-1]["clocks"][index])
        result = replay["result"]
        points[side].append(0.5 if result == "1/2-1/2" else float((result == "1-0") == white))
        plies.append(len(frames) - 1)
        reasons[replay["reason"]] += 1
        opening[side][" ".join(frames[i]["move"] for i in own[:3])] += 1
        queen = "Q" if white else "q"
        queen8.append(sum(1 for i in own[:8] if frames[i - 1]["board"][(ord(frames[i]["move"][0]) - 97) + 8 * (int(frames[i]["move"][1]) - 1)] == queen))
        who = "nobody"
        for i in range(1, len(frames) - 2):
            gap = material(frames[i]["board"], white) - material(frames[i]["board"], not white)
            later = material(frames[i + 2]["board"], white) - material(frames[i + 2]["board"], not white)
            if abs(gap) >= 3 and gap * later > 0 and abs(later) >= 2:
                who = "team" if gap > 0 else "opponent"
                break
        first[who] += 1
    n = len(games)
    if not n:
        print(f"{team}: no games"); return
    every = points["white"] + points["black"]
    print(f"{team} v{version}: {n} games {games[0][0][:16]} to {games[-1][0][:16]}; score {statistics.fmean(every):.1%} "
          f"(White {statistics.fmean(points['white']) if points['white'] else float('nan'):.1%} of {len(points['white'])}, "
          f"Black {statistics.fmean(points['black']) if points['black'] else float('nan'):.1%} of {len(points['black'])}); "
          f"median plies {statistics.median(plies):.0f}")
    print("  seconds a move by own move number: " + ", ".join(
        f"{a}-{b if b < 999 else ''}: {statistics.median(v):.1f} (mean {statistics.fmean(v):.1f})" for (a, b), v in think.items() if v))
    print(f"  clock at the end: median {statistics.median(final):.0f} s, lowest {min(final):.0f} s")
    print(f"  first a piece up: team {first['team'] / n:.0%}, opponent {first['opponent'] / n:.0%}, nobody {first['nobody'] / n:.0%}; "
          f"queen moves in the first 8: mean {statistics.fmean(queen8):.2f}, 3+ in {sum(q >= 3 for q in queen8) / n:.0%}")
    print(f"  endings {dict(reasons.most_common(4))}")
    for side in ("white", "black"):
        print(f"  as {side}: " + ", ".join(f"{line} x{count}" for line, count in opening[side].most_common(5)))


if __name__ == "__main__":
    profile(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None,
            int(sys.argv[4]) if len(sys.argv) > 4 else None)
