#!/usr/bin/env python3
"""Hidden checks by material: is a team checked from the fog because it is behind, or more than others at the same material?

    PYTHONPATH=~/fow-sprint/repo python king-bands.py [SINCE=2026-11-15] [MIN_RATING=1700] [FIRST_PLY=12]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules, plus our
version-10 ladder games (opponents rated MIN_RATING or more).  Every ply from FIRST_PLY on is
booked to the side that did NOT move (the side whose king it is), in the band of its settled
material: the balance (pawn 1, minor 3, rook 5, queen 9) the last time two plies had passed without
a capture, so an exchange under way does not move the band.

  share        of the team's plies that fall in the band (the confound itself)
  faced        hidden checks per 100 plies: after the move the mover attacks the king and the
               checked side sees none of the attackers
  king lost    of those, the game ends with the king taken at once
  cost         of those, the checked side is 2+ lower six plies on (king losses left out);
               "base" is the same for plies with no check
  open         share of the positions before the move in which a queen, rook, bishop or knight
               move to a check square the defender does not see existed, and how often it was played

A second table describes the same positions (the defender has just moved): whether the other side
still has a queen and whether the defender sees it, where the defender's king stands, how many
squares a check could come from and how many of them the defender sees, the men on both sides, and
the open hidden checks by checking piece.

Per team and band, strongest teams first.  One-off analysis script.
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
FIRST = int(sys.argv[3]) if len(sys.argv) > 3 else 12
OURS = "Preface v10 (ladder)"
VALUE = ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
BANDS = ("behind 2+", "level", "ahead 2+")
AFTER = 6
TEAMS = 14


def balance(board: chess.Board) -> int:
    """White's material minus Black's."""
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))) for kind, value in VALUE)


def band(own: int) -> str:
    return BANDS[0] if own <= -2 else BANDS[2] if own >= 2 else BANDS[1]


def open_hidden(board: chess.Board, defender: bool, view: str) -> set[tuple[int, int]]:
    """Queen, rook, bishop and knight moves of the other side to a check square the defender does not see."""
    king = board.king(defender)
    occupied = board.occupied
    diagonal = chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied]
    straight = (chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied] |
                chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied])
    own = board.occupied_co[not defender]
    found = set()
    for kind, squares in ((chess.BISHOP, diagonal), (chess.ROOK, straight), (chess.QUEEN, diagonal | straight),
                          (chess.KNIGHT, chess.BB_KNIGHT_ATTACKS[king])):
        for origin in board.pieces(kind, not defender):
            if board.attacks_mask(origin) & chess.BB_SQUARES[king]:
                continue                                  # it gives check already
            for target in chess.scan_forward(board.attacks_mask(origin) & squares & ~own):
                if view[target] == "?":
                    found.add((origin, target))
    return found


def describe(board: chess.Board, defender: bool, view: str, found: set[tuple[int, int]]) -> dict[str, float]:
    """The defender's king and what stands around it, for the second table."""
    king = board.king(defender)
    occupied = board.occupied
    lines = (chess.BB_DIAG_ATTACKS[king][chess.BB_DIAG_MASKS[king] & occupied] | chess.BB_RANK_ATTACKS[king][chess.BB_RANK_MASKS[king] & occupied] |
             chess.BB_FILE_ATTACKS[king][chess.BB_FILE_MASKS[king] & occupied] | chess.BB_KNIGHT_ATTACKS[king])
    rank = chess.square_rank(king) if defender else 7 - chess.square_rank(king)
    queens = board.pieces(chess.QUEEN, not defender)
    men = lambda side: sum(len(board.pieces(kind, side)) for kind in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
    out = {"described": 1, "their_queen": bool(queens), "queen_seen": bool(queens) and any(view[sq] != "?" for sq in queens),
           "back_rank": rank == 0, "advanced": rank >= 2, "lines": chess.popcount(lines),
           "watched": sum(view[sq] != "?" for sq in chess.scan_forward(lines)), "own_queen": bool(board.pieces(chess.QUEEN, defender)),
           "own_men": men(defender), "their_men": men(not defender)}
    for origin, _ in found:
        out["open_" + chess.piece_name(board.piece_type_at(origin))] = out.get("open_" + chess.piece_name(board.piece_type_at(origin)), 0) + 1
    return out


def games(rating: dict[str, float]):
    """(white name, black name, moves, result, reason) of every game that counts."""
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
        moves = [frame["move"] for frame in g["frames"][1:]]
        yield (OURS if white else "(opponent)"), ("(opponent)" if white else OURS), moves, g["result"], g.get("reason", "")


def replay(white: str, black: str, ucis: list[str], result: str, reason: str, tally) -> None:
    moves = [chess.Move.from_uci(u) for u in ucis]
    truth = FowBoard()
    settled = quiet = 0
    balances = [0]                                        # White minus Black after so many plies
    checks = []                                           # (ply, team, band, own settled material, hidden check, king lost)
    waiting = None                                        # hidden checking moves open in the position before this ply
    features = None
    for ply, move in enumerate(moves):
        mover = truth.turn
        taker = white if not mover else black
        own = -settled if mover else settled              # the side that does not move, before the move
        capture = truth.is_capture(move)
        if waiting is not None:
            s = tally[taker][band(own)]
            s["positions"] += 1
            s["open"] += bool(waiting)
            s["played"] += (move.from_square, move.to_square) in waiting
            for key, value in features.items():
                s[key] += value
            queen = "queen" if features["their_queen"] else "noqueen"
            s[queen + "_positions"] += 1
            s[queen + "_played"] += (move.from_square, move.to_square) in waiting
        truth.push(move)
        quiet = 0 if capture else quiet + 1
        balances.append(balance(truth))
        king = truth.king(not mover)
        if king is None or truth.king(mover) is None:
            break
        if ply + 1 >= FIRST:
            attackers = truth.attackers(mover, king)
            hidden = False
            if attackers:
                view = observation(truth, not mover)
                hidden = all(view[sq] == "?" for sq in attackers)
            lost = hidden and ply + 2 == len(moves) and "capturable" in reason and result == ("1-0" if mover else "0-1")
            checks.append((ply, taker, band(own), own, hidden, lost, not mover))
        if quiet >= 2:
            settled = balances[-1]
        waiting = None
        if ply + 2 >= FIRST and ply + 1 < len(moves):     # the position now on the board, the mover's king, before the reply
            view = observation(truth, mover)
            waiting = open_hidden(truth, mover, view)
            features = describe(truth, mover, view, waiting)
    for ply, team, name, own, hidden, lost, side in checks:
        s = tally[team][name]
        later = balances[min(ply + 1 + AFTER, len(balances) - 1)]
        dropped = (later if side else -later) <= own - 2
        s["plies"] += 1
        if hidden:
            s["faced"] += 1
            s["king_lost"] += lost
            s["cost"] += dropped and not lost
        else:
            s["plain"] += 1
            s["plain_cost"] += dropped


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    tally = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    count = 0
    for white, black, moves, result, reason in games(rating):
        replay(white, black, moves, result, reason, tally)
        count += 1
    rating[OURS] = 3000.0
    total = lambda team: sum(tally[team][name]["plies"] for name in BANDS)
    teams = sorted((t for t in tally if not t.startswith("(") and total(t) >= 15000), key=lambda t: -rating.get(t, 0))[:TEAMS]
    teams.insert(1, "(opponent)")                         # our opponents in the same ladder games: the like-for-like row
    print(f"{count} games since {SINCE} between {FLOOR:.0f}+ teams, plies from {FIRST}; settled material of the side whose king it is")
    print("team                  band        share | faced/100  king lost   cost (base)     | open   played when open")
    for team in teams:
        for name in BANDS:
            s = tally[team][name]
            n = max(s["plies"], 1)
            faced = max(s["faced"], 1)
            print(f"{team[:20]:20s}  {name:10s} {n / total(team):5.1%} |  {100 * s['faced'] / n:5.2f}     {s['king_lost'] / faced:5.1%}"
                  f"     {s['cost'] / faced:5.1%} ({s['plain_cost'] / max(s['plain'], 1):5.1%})  | {s['open'] / max(s['positions'], 1):5.1%}   {s['played'] / max(s['open'], 1):5.1%}"
                  f"   [{int(s['faced'])} checks]")
        print()
    print("the same positions: their queen on the board (and seen by the defender) | king on its back rank, on the third rank or beyond | squares a check"
          " could come from, share seen | own queen, own men, their men | open hidden checks per 100 positions by queen, rook, bishop, knight")
    for team in teams:
        for name in BANDS:
            s = tally[team][name]
            n = max(s["described"], 1)
            print(f"{team[:20]:20s}  {name:10s} | {s['their_queen'] / n:5.1%} ({s['queen_seen'] / max(s['their_queen'], 1):5.1%}) | {s['back_rank'] / n:5.1%} {s['advanced'] / n:5.1%}"
                  f" | {s['lines'] / n:4.1f} {s['watched'] / max(s['lines'], 1):5.1%} | {s['own_queen'] / n:5.1%} {s['own_men'] / n:4.2f} {s['their_men'] / n:4.2f}"
                  f" | {100 * s['open_queen'] / n:5.2f} {100 * s['open_rook'] / n:5.2f} {100 * s['open_bishop'] / n:5.2f} {100 * s['open_knight'] / n:5.2f}")
        print()


if __name__ == "__main__":
    main()
