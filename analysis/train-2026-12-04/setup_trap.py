#!/usr/bin/env python3
"""The set-up's bishop on f5: how often is it taken at once, by whom, and what do those games score?

    PYTHONPATH=~/fow-sprint/repo python setup_trap.py REPLAYS LEADERBOARD [SINCE=2026-12-01] [US_ID]

Our games as Black from the archive (the "slav" set-up plays ...c6, ...d5, ...Bf5 in that order).  For each: the
ply of ...Bf5, whether White's very next move takes on f5 and with what, whether we take back, and the result.
Then the same by opponent and by day, and what the other Black games against the same opponents score.
One-off analysis script: moves only, no engine.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
from sprint.data.replay_store import _shard_paths, iter_shard_records

ME = "<team-player-id>"
LATER = 24  # plies: "later" is a capture on f5 before this one


def main() -> None:
    replays, leaderboard = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    since = sys.argv[3] if len(sys.argv) > 3 else "2026-12-01"
    me = sys.argv[4] if len(sys.argv) > 4 else ME
    rating = {p["id"]: float(p["rating"] or 0) for p in json.loads(leaderboard.read_text())["players"]}
    games: dict[str, dict] = {}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            if record.get("blackPlayerId") == me and str(record.get("createdAt")) >= since and record.get("blackVersion") in (11, 12):
                games[record["id"]] = record
    rows = []
    for record in games.values():
        moves = record["moves"]
        points = {"0-1": 1.0, "1/2-1/2": 0.5, "1-0": 0.0}.get(record["result"])
        if points is None:
            continue
        row = dict(id=record["id"], at=record["createdAt"], opp=record["white"], opp_id=record["whitePlayerId"], ov=record["whiteVersion"],
                   v=record["blackVersion"], points=points, plies=len(moves), first=moves[0] if moves else "", kind="no Bf5", ply=-1, taker="", line="")
        if "c8f5" in moves[:16]:
            at = moves.index("c8f5")
            board = chess.Board()
            for uci in moves[:at + 1]:
                board.push(chess.Move.from_uci(uci))          # the first moves are plain chess: no king is left hanging here
            reply = moves[at + 1] if at + 1 < len(moves) else ""
            row["ply"], row["line"] = at, " ".join(moves[:at + 3])
            if reply[2:4] == "f5":
                row["taker"] = board.piece_at(chess.parse_square(reply[:2])).symbol().upper() + reply[:2]
                back = moves[at + 2] if at + 2 < len(moves) else ""
                row["kind"] = "taken, taken back" if back[2:4] == "f5" else "LOST"
            else:
                aimed = [board.piece_at(square).symbol().upper() + chess.square_name(square) for square in board.attackers(chess.WHITE, chess.F5)]
                row["kind"] = "stands, attacked" if aimed else "stands"
                for later in range(at + 2, min(len(moves) - 1, LATER)):      # the bishop still on f5, taken there in the opening
                    if later % 2 == 1 and moves[later][:2] == "f5":
                        break
                    if later % 2 == 0 and moves[later][2:4] == "f5":
                        row["kind"] = "later, taken back" if moves[later + 1][2:4] == "f5" else "LOST LATER"
                        row["ply"], row["line"] = later, " ".join(moves[:later + 2])
                        break
        rows.append(row)
    rows.sort(key=lambda r: r["at"])
    print(f"{len(rows)} games as Black since {since} in the archive (v11 {sum(r['v'] == 11 for r in rows)}, v12 {sum(r['v'] == 12 for r in rows)})")
    for version in (11, 12):
        print(f"v{version}:")
        for kind in ("LOST", "LOST LATER", "taken, taken back", "later, taken back", "stands, attacked", "stands", "no Bf5"):
            pick = [r for r in rows if r["v"] == version and r["kind"] == kind]
            if pick:
                print(f"  {kind:18s} {len(pick):3d} games, score {sum(r['points'] for r in pick) / len(pick):4.0%}, opponents {sum(rating.get(r['opp_id'], 0) for r in pick) / len(pick):5.0f}"
                      f" | ...Bf5 at ply {sum(r['ply'] for r in pick) / len(pick):4.1f}")
    lost = [r for r in rows if r["kind"] == "LOST"]
    print("the games with the bishop lost on f5, oldest first")
    for r in lost:
        print(f"  {r['at'][:16]} {r['id']} v{r['v']} vs {r['opp'][:20]:20s} v{r['ov']:<3d} {rating.get(r['opp_id'], 0):5.0f} | {r['points']:.1f} in {r['plies']:3d} | by {r['taker']} | {r['line']}")
    print("taken on f5 later in the opening and not taken back")
    for r in rows:
        if r["kind"] == "LOST LATER":
            print(f"  {r['at'][:16]} {r['id']} v{r['v']} vs {r['opp'][:20]:20s} v{r['ov']:<3d} {rating.get(r['opp_id'], 0):5.0f} | {r['points']:.1f} in {r['plies']:3d} | {r['line']}")
    print("by opponent: Black games with the bishop lost, and the opponent's other games against our Black")
    by = defaultdict(list)
    for r in rows:
        by[r["opp"]].append(r)
    for opp, games_ in sorted(by.items(), key=lambda item: -rating.get(item[1][0]["opp_id"], 0)):
        hit = [r for r in games_ if r["kind"] == "LOST"]
        if not hit:
            continue
        rest = [r for r in games_ if r["kind"] != "LOST"]
        versions = sorted({r["ov"] for r in hit})
        print(f"  {opp[:22]:22s} {rating.get(games_[0]['opp_id'], 0):5.0f} | lost on f5 in {len(hit)} of {len(games_)} (their versions {versions}), score {sum(r['points'] for r in hit) / len(hit):4.0%}"
              f" | other {len(rest)} games {sum(r['points'] for r in rest) / len(rest) if rest else float('nan'):4.0%}"
              f" | first moves there {sorted({r['line'] for r in hit})[:3]}")
    print("by day: Black games, bishop lost on f5")
    days = defaultdict(lambda: [0, 0])
    for r in rows:
        days[r["at"][:10]][0] += 1
        days[r["at"][:10]][1] += r["kind"] == "LOST"
    for day, (n, hit) in sorted(days.items()):
        print(f"  {day}: {hit:2d} of {n:3d} = {hit / n:4.0%}")
    takers = defaultdict(int)
    for r in lost:
        takers[r["taker"][0]] += 1
    print("taken by:", dict(takers), "| White's first move in those games:", dict(sorted(defaultdict(int, {m: sum(r['first'] == m for r in lost) for m in {r['first'] for r in lost}}).items())))


if __name__ == "__main__":
    main()
