#!/usr/bin/env python3
"""How named opponents beat us: our games against them on the truth ruler, game by game and against the rest.

    PYTHONPATH=~/fow-sprint/repo python top_games.py DATA_DIR LEADERBOARD [US=Preface]

DATA_DIR is a ruler set of our own games (build_truth.py shards, one engine).  The true-board value of the
position before every move gives our STAND (our win probability with best play from there, depth 8); a move's
regret lowers the mover's stand, so a game is  start + what they give away - what we give away + drift  (drift:
what depth 8 did not see).  Per game and per group of games:

  given away    our regret summed over the game, split by the size of the error (small < 0.05 <= medium < 0.15 <= large)
  turning error our last large error made from a stand of OPEN or more after which the stand never comes back to it;
                its kind: king (leaves the king to be taken), in sight (the reply wins a pawn or more by a capture at
                once), deep (neither)
  first piece   who is first three pawns up for two plies, and when
  king          in the games we lose: was the game still open (stand OPEN+) before the move that left the king, were
                we in check, did we see a checker
  sees          the share of the enemy's men the mover has in view

One-off analysis script; nothing is fitted here.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np
from sprint.data.build_dataset import game_index_for

STEPS, UNKNOWN = 250, 255
SMALL, LARGE, OPEN, PIECE_UP, PAWN = 0.05, 0.15, 0.35, 3, 100
VALUE = np.zeros(13)
VALUE[[1, 2, 3, 4, 5]] = (1, 3, 3, 5, 9)
VALUE[[7, 8, 9, 10, 11]] = (-1, -3, -3, -5, -9)
PIECES = {1: chess.PAWN, 2: chess.KNIGHT, 3: chess.BISHOP, 4: chess.ROOK, 5: chess.QUEEN, 6: chess.KING}
FOCUS = (("duck", (26,)), ("Magnus RLsen", (11, 12)), ("Foggy Fischer", (18, 19)), ("Knight Vision", (37,)))


def checker_seen(board: np.ndarray, latest: np.ndarray) -> tuple[bool, bool]:
    """(the mover is in check, the mover sees at least one checker) on a mover-relative board."""
    position = chess.Board(None)
    for square, code in enumerate(board):
        if 1 <= code <= 6:
            position.set_piece_at(square, chess.Piece(PIECES[int(code)], chess.WHITE))
        elif 7 <= code <= 12:
            position.set_piece_at(square, chess.Piece(PIECES[int(code) - 6], chess.BLACK))
    king = position.king(chess.WHITE)
    if king is None:
        return False, False
    checkers = list(position.attackers(chess.BLACK, king))
    return bool(checkers), any(8 <= latest[square] <= 13 for square in checkers)


def read(folder: Path) -> dict[str, dict]:
    """One entry a game: its rows in ply order, as arrays."""
    games: dict[str, dict] = {}
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path, allow_pickle=True) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            hit = flat == (data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64))[owner]
            played, hang = np.full(n, UNKNOWN, dtype=np.int64), np.zeros(n, dtype=np.int64)
            played[owner[hit]] = truth[hit]
            hang[owner[hit]] = data["legal_hang"].astype(np.int64)[hit] * 4
            board, latest = data["board"], data["obs"][:, -1, :]
            enemy = (board >= 7).sum(axis=1)
            seen = ((latest >= 8) & (latest <= 13)).sum(axis=1)
            name = {game_index_for(str(game)): str(game) for game in data["g_id"]}
            columns = dict(ply=data["ply"].astype(np.int64), team=data["team"], opp=data["opp"], version=data["version"], opp_version=data["opp_version"],
                           color=data["color"], result=data["result"], best=best, played=played, hang=hang, balance=VALUE[board].sum(axis=1),
                           in_check=data["in_check"], loses=data["move_loses"], enemy=enemy, seen=seen, used=data["used"], clock=data["clock"],
                           row=np.arange(n))
            index = data["game"]
            for number in np.unique(index):
                rows = np.flatnonzero(index == number)
                rows = rows[np.argsort(columns["ply"][rows])]
                game = {key: value[rows] for key, value in columns.items()}
                game["board"], game["latest"] = board[rows], latest[rows]
                games[name[int(number)]] = game
    return games


def digest(game: dict, us: int) -> dict:
    ours = game["team"] == us
    judged = (game["best"] >= 0) & (game["played"] != UNKNOWN)
    regret = np.where(judged, (game["best"] - game["played"]) / STEPS, 0.0)
    stand = np.where(ours, game["best"] / STEPS, 1 - game["best"] / STEPS)      # ours, before the move
    stand = np.where(game["best"] >= 0, stand, np.nan)
    balance = np.where(ours, game["balance"], -game["balance"])                # our men minus theirs, before the move
    first = int(np.flatnonzero(ours)[0])
    points = game["result"][first] / 2
    out = dict(points=points, plies=int(game["ply"][-1]) + 1, white=bool(game["color"][first]), version=int(game["version"][first]),
               opp=int(game["opp"][first]), opp_version=int(game["opp_version"][first]), start=float(stand[0]))
    for label, mask in (("own", ours), ("their", ~ours)):
        r = regret[mask & judged]
        out[f"{label}_moves"] = int((mask & judged).sum())
        out[f"{label}_regret"] = float(r.sum())
        out[f"{label}_small"], out[f"{label}_medium"], out[f"{label}_large"] = (float(r[r < SMALL].sum()), float(r[(r >= SMALL) & (r < LARGE)].sum()),
                                                                             float(r[r >= LARGE].sum()))
        out[f"{label}_large_n"] = int((r >= LARGE).sum())
        out[f"{label}_enemy"], out[f"{label}_seen"] = int(game["enemy"][mask].sum()), int(game["seen"][mask].sum())
        out[f"{label}_used"] = float(game["used"][mask].mean())
    out["drift"] = (points - out["start"]) - (out["their_regret"] - out["own_regret"])
    for mark in (20, 30, 40, 60):
        at = np.flatnonzero(game["ply"] >= mark)
        out[f"stand{mark}"] = float(stand[at[0]]) if len(at) else np.nan
    out["piece"], out["piece_ply"] = 0, -1
    for i in range(len(balance) - 2):
        if abs(balance[i]) >= PIECE_UP and balance[i] * balance[i + 2] > 0 and abs(balance[i + 2]) >= PIECE_UP:
            out["piece"], out["piece_ply"] = int(np.sign(balance[i])), int(game["ply"][i])
            break
    # the turning error: our last large error from an open game after which the stand never comes back
    out["turn"], out["turn_ply"], out["turn_from"], out["turn_size"], out["open_errors"] = "", -1, np.nan, np.nan, 0
    if points < 1:
        later_best = np.maximum.accumulate(np.nan_to_num(stand, nan=0.0)[::-1])[::-1]     # the best stand from here to the end
        for i in np.flatnonzero(ours & judged & (regret >= LARGE) & (np.nan_to_num(stand) >= OPEN)):
            out["open_errors"] += 1
            if i + 1 >= len(stand) or later_best[i + 1] < OPEN:
                kind = "king" if game["loses"][i] else "in sight" if game["hang"][i] >= PAWN else "deep"
                out["turn"], out["turn_ply"], out["turn_from"], out["turn_size"] = kind, int(game["ply"][i]), float(stand[i]), float(regret[i])
    out["king"] = ""
    if points == 0:
        last = int(np.flatnonzero(ours)[-1])
        if game["loses"][last]:
            in_check, seen = checker_seen(game["board"][last], game["latest"][last])
            was = "open" if np.nan_to_num(stand[last]) >= OPEN else "lost"
            out["king"] = f"{was}, " + ("not in check" if not in_check else "check seen" if seen else "check unseen")
            out["king_stand"] = float(np.nan_to_num(stand[last]))
    return out


def summary(label: str, games: list[dict]) -> None:
    if not games:
        return
    n = len(games)

    def mean(key: str) -> float:
        return float(np.nanmean([game[key] for game in games]))

    own_moves, their_moves = sum(g["own_moves"] for g in games), sum(g["their_moves"] for g in games)
    own, their = sum(g["own_regret"] for g in games) / own_moves, sum(g["their_regret"] for g in games) / their_moves
    lost = [g for g in games if g["points"] == 0]
    turned = [g for g in lost if g["turn"]]
    kinds = {kind: sum(g["turn"] == kind for g in lost) for kind in ("king", "in sight", "deep")}
    first = [g for g in games if g["piece"]]
    won_first = [g for g in first if g["piece"] > 0]
    kings = defaultdict(int)
    for g in lost:
        kings[g["king"] or "other"] += 1
    print(f"\n{label}: {n} games, score {sum(g['points'] for g in games) / n:.0%}, {mean('plies'):.0f} plies")
    print(f"  a move: we give away {own:.2%}, they {their:.2%}, net {their - own:+.2%} | large errors /1000: ours {1000 * sum(g['own_large_n'] for g in games) / own_moves:.0f},"
          f" theirs {1000 * sum(g['their_large_n'] for g in games) / their_moves:.0f}")
    print(f"  a game: start {mean('start'):.2f} | we give away {mean('own_regret'):.2f} = small {mean('own_small'):.2f} + medium {mean('own_medium'):.2f} + large {mean('own_large'):.2f}"
          f" | they give away {mean('their_regret'):.2f} = {mean('their_small'):.2f} + {mean('their_medium'):.2f} + {mean('their_large'):.2f} | drift {mean('drift'):+.2f}")
    print(f"  our stand at ply 20 / 30 / 40 / 60: {mean('stand20'):.2f} / {mean('stand30'):.2f} / {mean('stand40'):.2f} / {mean('stand60'):.2f}")
    print(f"  first piece: ours in {len(won_first)} of {len(first)} games (ply {np.mean([g['piece_ply'] for g in won_first]) if won_first else float('nan'):.0f}),"
          f" theirs at ply {np.mean([g['piece_ply'] for g in first if g['piece'] < 0]) if len(first) > len(won_first) else float('nan'):.0f};"
          f" score after winning it {np.mean([g['points'] for g in won_first]) if won_first else float('nan'):.0%}, after losing it"
          f" {np.mean([g['points'] for g in first if g['piece'] < 0]) if len(first) > len(won_first) else float('nan'):.0%}")
    if lost:
        print(f"  the {len(lost)} lost games: turning error in {len(turned)} ({kinds}), at ply {np.mean([g['turn_ply'] for g in turned]) if turned else float('nan'):.0f}"
              f" from a stand of {np.mean([g['turn_from'] for g in turned]) if turned else float('nan'):.2f}; large errors from an open game, a lost game: "
              f"{np.mean([g['open_errors'] for g in lost]):.1f}; king: {dict(kings)}")
    print(f"  sees: we {sum(g['own_seen'] for g in games) / max(1, sum(g['own_enemy'] for g in games)):.0%} of their men, they"
          f" {sum(g['their_seen'] for g in games) / max(1, sum(g['their_enemy'] for g in games)):.0%} of ours | seconds a move: we {mean('own_used'):.1f}, they {mean('their_used'):.1f}")


def main() -> None:
    folder, leaderboard = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    us_name = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    index = json.loads((folder / "teams.json").read_text())
    players = {p["id"]: p for p in json.loads(leaderboard.read_text())["players"]}
    name = {number: players[key]["name"] for key, number in index.items() if key in players}
    rating = {number: float(players[key]["rating"] or 0) for key, number in index.items() if key in players}
    us = next(number for number, team in name.items() if team == us_name)
    games = {key: digest(game, us) for key, game in read(folder).items()}
    for game in games.values():
        game["opp_name"], game["opp_rating"] = name.get(game["opp"], "?"), rating.get(game["opp"], 0.0)
    print(f"{folder.name}: {len(games)} games of {us_name}; ratings of {leaderboard.name}; a game is OPEN at a stand of {OPEN} or more")
    focus = {team: versions for team, versions in FOCUS}
    for team, versions in FOCUS:
        print(f"\n--- v12 against {team} v{'/'.join(map(str, versions))}, game by game")
        for key, g in sorted(games.items(), key=lambda item: item[1]["plies"]):
            if g["version"] != 12 or g["opp_name"] != team or g["opp_version"] not in versions:
                continue
            piece = f"first piece {'ours' if g['piece'] > 0 else 'theirs'} at {g['piece_ply']}" if g["piece"] else "no piece ahead"
            turn = f"turning error at {g['turn_ply']} ({g['turn']}, {g['turn_size']:.2f} from {g['turn_from']:.2f})" if g["turn"] else "no turning error"
            print(f"  {key} {'W' if g['white'] else 'B'} v{g['opp_version']} {g['points']:.1f} in {g['plies']:3d} | stand 20/30/40: {g['stand20']:.2f} {g['stand30']:.2f} {g['stand40']:.2f}"
                  f" | gave {g['own_regret']:.2f} ({g['own_large_n']} large), got {g['their_regret']:.2f} ({g['their_large_n']}), drift {g['drift']:+.2f} | {piece} | {turn} | king: {g['king'] or '-'}")

    def pick(version: int, rule) -> list[dict]:
        return [g for g in games.values() if g["version"] == version and rule(g)]

    def in_focus(g: dict) -> bool:
        return g["opp_name"] in focus and g["opp_version"] in focus[g["opp_name"]]

    for team, versions in FOCUS:
        summary(f"v12 against {team} v{'/'.join(map(str, versions))}", pick(12, lambda g: g["opp_name"] == team and g["opp_version"] in versions))
        summary(f"v11 against {team} (versions {sorted({g['opp_version'] for g in pick(11, lambda g: g['opp_name'] == team)})})", pick(11, lambda g: g["opp_name"] == team))
    for version in (12, 11):
        summary(f"v{version} against teams of 1950+", pick(version, lambda g: g["opp_rating"] >= 1950))
        summary(f"v{version} against 1800-1949", pick(version, lambda g: 1800 <= g["opp_rating"] < 1950))
        summary(f"v{version} against teams under 1800", pick(version, lambda g: g["opp_rating"] < 1800))


if __name__ == "__main__":
    main()
