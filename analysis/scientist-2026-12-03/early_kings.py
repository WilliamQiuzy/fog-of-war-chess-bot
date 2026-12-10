"""Early king losses across the field, and the two queen-pin set-ups (White c3/c4 + Qa4, Black c6 + Qa5).

From the compact archive (games since SINCE): per team (as the victim), how often its king is lost within the first
EARLY plies, and how games go when the other side has put its queen on a4 / a5 within its first FIRST own moves.
Usage: python early_kings.py SINCE [EARLY=24] [FIRST=5]
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import Counter, defaultdict


def main():
    since = sys.argv[1]
    early = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    games_as = defaultdict(lambda: [0, 0])          # (team, colour) -> [games, king lost by ply `early`]
    pin = defaultdict(lambda: [0, 0, 0.0])          # (victim team, set-up) -> [games, quick king wins for the setter, setter points]
    base = defaultdict(lambda: [0, 0.0])            # (victim team, victim colour) -> [games, opponent points] without the set-up
    latest = {}
    for fn in sorted(glob.glob('~/fow-sprint/data/replays/compact-*.jsonl.gz')):
        with gzip.open(fn, 'rt') as f:
            for line in f:
                g = json.loads(line)
                if g['createdAt'][:10] < since or not g['moves']:
                    continue
                moves = g['moves']
                n = len(moves)
                white, black = g['white'], g['black']
                res = g['result']
                wpts = 0.5 if res == '1/2-1/2' else 1.0 if res == '1-0' else 0.0
                king = g['reason'] == 'King capturable'
                # the loser of a king-capturable game is the side that made the last move
                loser_white = (n % 2 == 1)
                for team, colour in ((white, 'w'), (black, 'b')):
                    games_as[(team, colour)][0] += 1
                if king and n <= early:
                    games_as[(white if loser_white else black, 'w' if loser_white else 'b')][1] += 1
                wm = moves[0::2][:first]
                bm = moves[1::2][:first]
                qa4 = 'd1a4' in wm
                qa5 = 'd8a5' in bm
                if qa4:
                    rec = pin[(black, 'white Qa4')]
                    rec[0] += 1
                    rec[1] += int(king and n <= early and not loser_white)
                    rec[2] += wpts
                else:
                    base[(black, 'b')][0] += 1
                    base[(black, 'b')][1] += wpts
                if qa5:
                    rec = pin[(white, 'black Qa5')]
                    rec[0] += 1
                    rec[1] += int(king and n <= early and loser_white)
                    rec[2] += 1.0 - wpts
                else:
                    base[(white, 'w')][0] += 1
                    base[(white, 'w')][1] += 1.0 - wpts
    print(f"since {since}; early = king lost within {early} plies; set-up = queen to a4/a5 within the setter's first {first} moves")
    print("victim team | as White: games, early king loss | as Black: games, early king loss")
    teams = sorted({t for t, _ in games_as}, key=lambda t: -(games_as[(t, 'w')][0] + games_as[(t, 'b')][0]))
    for t in teams[:45]:
        w, b = games_as[(t, 'w')], games_as[(t, 'b')]
        if w[0] + b[0] < 300:
            continue
        print(f"{t[:24]:24s} W {w[0]:5d} {100 * w[1] / max(1, w[0]):5.1f}%   B {b[0]:5d} {100 * b[1] / max(1, b[0]):5.1f}%")
    print("\nset-up results by victim (setter's score with it vs the opponents' score against that victim without it)")
    for (team, kind), rec in sorted(pin.items(), key=lambda kv: -kv[1][0]):
        if rec[0] < 25:
            continue
        colour = 'b' if kind == 'white Qa4' else 'w'
        bs = base[(team, colour)]
        print(f"{kind:10s} vs {team[:24]:24s} games {rec[0]:5d} quick king wins {100 * rec[1] / rec[0]:5.1f}%  setter score {rec[2] / rec[0]:.3f}  (others' score vs this team in that colour: {bs[1] / max(1, bs[0]):.3f}, n={bs[0]})")


if __name__ == '__main__':
    main()
