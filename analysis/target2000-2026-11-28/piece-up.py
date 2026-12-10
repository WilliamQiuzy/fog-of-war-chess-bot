#!/usr/bin/env python3
"""A piece up: how the lead is lost, team by team, on one ruler.

    PYTHONPATH=~/fow-sprint/repo python piece-up.py [SINCE=2026-11-15] [MIN_RATING=1700] [LOW=2] [HIGH=4]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules, plus our
version-10 ladder games (opponents rated MIN_RATING or more).  A side's own move counts for the
band when its settled material (the balance the last time two plies passed without a capture;
pawn 1, minor 3, rook 5, queen 9) stood at LOW..HIGH before the move, from ply 12 on.

Every knight, bishop, rook or queen the other side then takes is one event, booked by how it came
about, looking at the position in which the side chose its last move:

  walked quiet     it had just moved the piece there by a quiet move
  walked capture   it had just taken there and was taken back
  stood, old       the piece stood there and the taker already attacked it two plies earlier
  stood, fresh     the piece stood there; the attack came with the other side's last move
  stood, opened    the piece stood there; its own last move let the taker through

each split by whether it saw the taker when it chose.  The cost of an event is the piece, less
what its own move had just taken on that square, less the taker if it took back at once.  A king
lost in the band is booked apart: the check was there and not answered (seen or unseen
attackers), or the side's own move let it in.  Per team: events and cost per 100 own moves in the
band, and how the games that reached the band ended.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-15"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
LOW = int(sys.argv[3]) if len(sys.argv) > 3 else 2
HIGH = int(sys.argv[4]) if len(sys.argv) > 4 else 4
FIRST = 12
OURS = "Preface v10 (ladder)"
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
KINDS = ("walked quiet", "walked capture", "stood, old", "stood, fresh", "stood, opened")
TEAMS = 16


def balance(board: chess.Board) -> int:
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))) for kind, value in VALUE.items())


def games(rating: dict[str, float]):
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] >= SINCE and rating.get(g["white"], 0) >= FLOOR and rating.get(g["black"], 0) >= FLOOR:
                    yield g["white"], g["black"], g["moves"], g["result"], g.get("reason", "")
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(g["black"] if white else g["white"], 0) < FLOOR:
            continue
        yield (OURS if white else "(opponent)"), ("(opponent)" if white else OURS), [f["move"] for f in g["frames"][1:]], g["result"], g.get("reason", "")


def replay(white: str, black: str, ucis: list[str], result: str, reason: str, tally) -> None:
    moves = [chess.Move.from_uci(u) for u in ucis]
    truth = FowBoard()
    boards = [truth.copy(stack=False)]                   # boards[i]: the position after i plies
    settled_after = [0]                                  # White minus Black, settled, after i plies
    settled = quiet = 0
    for move in moves:
        capture = truth.is_capture(move)
        truth.push(move)
        quiet = 0 if capture else quiet + 1
        if quiet >= 2:
            settled = balance(truth)
        boards.append(truth.copy(stack=False))
        settled_after.append(settled)
        if truth.king(True) is None or truth.king(False) is None:
            break
    played = len(boards) - 1
    name = {True: white, False: black}
    own = lambda side, plies: settled_after[plies] if side else -settled_after[plies]
    in_band = lambda side, plies: plies >= FIRST and LOW <= own(side, plies) <= HIGH
    reached = {True: False, False: False}
    for t in range(played):                              # move t is made in boards[t]
        side = boards[t].turn
        if in_band(side, t):
            tally[name[side]]["moves"] += 1
            reached[side] = True
    for side in (True, False):
        if reached[side]:
            s = tally[name[side]]
            points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == side)
            s["games"] += 1
            s["won" if points == 1.0 else "drawn" if points == 0.5 else "lost"] += 1
            s[("draw: " if points == 0.5 else "loss: " if points == 0.0 else "win: ") + reason.lower()] += 1
    for t in range(2, played):                           # the other side's capture is move t; ours was move t - 1
        move = moves[t]
        taker_side = boards[t].turn
        side = not taker_side
        if not in_band(side, t - 1):
            continue
        victim = boards[t].piece_at(move.to_square)
        if victim is None or victim.color != side or VALUE[victim.piece_type] < 3:
            continue
        chose, mine = boards[t - 1], moves[t - 1]        # the position in which the side chose its last move
        walked = mine.to_square == move.to_square
        took = VALUE[chose.piece_type_at(mine.to_square)] if walked and chose.piece_at(mine.to_square) is not None else 0
        origin = move.from_square
        if walked:
            kind = "walked capture" if took else "walked quiet"
        elif origin not in chose.attackers(taker_side, move.to_square):
            kind = "stood, opened"
        else:
            earlier = boards[t - 2]
            old = earlier.piece_at(origin) == chose.piece_at(origin) and origin in earlier.attackers(taker_side, move.to_square) \
                and earlier.piece_at(move.to_square) == chose.piece_at(move.to_square)
            kind = "stood, old" if old else "stood, fresh"
        seen = observation(chose, side)[origin] != "?"
        retaken = t + 1 < played and moves[t + 1].to_square == move.to_square
        cost = VALUE[victim.piece_type] - took - (VALUE[boards[t].piece_type_at(origin)] if retaken else 0)
        s = tally[name[side]]
        key = kind + (" (seen)" if seen else " (unseen)")
        s[key] += 1
        s[key + " cost"] += cost
        s[kind] += 1
        s[kind + " cost"] += cost
        s["events"] += 1
        s["cost"] += cost
        s["checked when choosing"] += bool(chose.attackers(taker_side, chose.king(side)))
        s[kind + " victim " + chess.piece_name(victim.piece_type)] += 1
    if "capturable" in reason.lower() and result in ("1-0", "0-1") and played >= 2:
        loser = result == "0-1"                          # True: White lost
        last = played - 1                                # the loser's last move, made in boards[last]
        if boards[last].turn == loser and in_band(loser, last):
            chose, after = boards[last], boards[played]
            king = after.king(loser)
            s = tally[name[loser]]
            if king is not None and after.attackers(not loser, king):
                was = chose.attackers(not loser, chose.king(loser))
                if was:
                    view = observation(chose, loser)
                    s["king: check not answered (unseen)" if all(view[sq] == "?" for sq in was) else "king: check not answered (seen)"] += 1
                else:
                    s["king: own move let it in"] += 1
                s["kings"] += 1


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    tally = defaultdict(lambda: defaultdict(float))
    count = 0
    for white, black, moves, result, reason in games(rating):
        replay(white, black, moves, result, reason, tally)
        count += 1
    rating[OURS] = 3000.0
    teams = sorted((t for t in tally if not t.startswith("(") and tally[t]["moves"] >= 1500), key=lambda t: -rating.get(t, 0))[:TEAMS]
    teams.insert(1, "(opponent)")                         # our opponents in the same ladder games: the like-for-like row
    per = lambda s, key: 100 * s[key] / max(s["moves"], 1)
    print(f"{count} games since {SINCE} between {FLOOR:.0f}+ teams; own moves with settled material {LOW}..{HIGH} ahead, from ply {FIRST}")
    print("\nhow the games that reached the band ended")
    print("team                  games   won  drawn   lost  score | own moves in band, per game")
    for team in teams:
        s = tally[team]
        n = max(s["games"], 1)
        print(f"{team[:20]:20s} {int(s['games']):6d} {s['won'] / n:5.1%} {s['drawn'] / n:5.1%} {s['lost'] / n:5.1%}  {(s['won'] + s['drawn'] / 2) / n:5.1%} |"
              f" {int(s['moves']):6d}  {s['moves'] / n:5.1f}")
    print("\npieces (knight or better) taken per 100 own moves in the band: events, cost in points; then by kind: events / cost")
    print("team                 | all: events cost | " + " | ".join(f"{kind:14s}" for kind in KINDS) + " | kings lost /100: unanswered unseen, seen, own move")
    for team in teams:
        s = tally[team]
        cells = " | ".join(f"{per(s, kind):5.2f} / {per(s, kind + ' cost'):5.2f}" for kind in KINDS)
        print(f"{team[:20]:20s} |  {per(s, 'events'):5.2f} {per(s, 'cost'):6.2f}   | {cells} |  "
              f"{per(s, 'king: check not answered (unseen)'):5.2f} {per(s, 'king: check not answered (seen)'):5.2f} {per(s, 'king: own move let it in'):5.2f}")
    print("\ncost per 100 own moves by whether the side saw the taker when it chose: seen / unseen")
    print("team                 | " + " | ".join(f"{kind:14s}" for kind in KINDS))
    for team in teams:
        s = tally[team]
        print(f"{team[:20]:20s} | " + " | ".join(f"{per(s, kind + ' (seen) cost'):5.2f} / {per(s, kind + ' (unseen) cost'):5.2f}" for kind in KINDS))
    print("\nendings of the games that reached the band (share of those games)")
    reasons = sorted({key for team in teams for key in tally[team] if key.startswith(("draw: ", "loss: "))})
    for team in teams:
        s = tally[team]
        n = max(s["games"], 1)
        print(f"{team[:20]:20s} " + "  ".join(f"{key} {s[key] / n:4.1%}" for key in reasons if s[key] / n >= 0.005))


if __name__ == "__main__":
    main()
