#!/usr/bin/env python3
"""Archived games as training shards WITH truth labels: Stockfish's word on every legal move, on the true board.

    PYTHONPATH=~/fow-sprint/repo python build_truth.py REPLAYS OUT_DIR LEADERBOARD [WORKERS=88]

    TRUTH_GAMES   how many games, newest first (default 20000)
    TRUTH_DEPTH   Stockfish's depth for a position, all its moves at once (default 8)
    TRUTH_NODES   a cap on the nodes of one position (default 0: none)
    TRUTH_MIN     both teams rated at least this on the leaderboard (default 1700)
    TRUTH_UNTIL   the last day a game may have been played on (default 2026-11-20)
    TRUTH_SINCE   the first day (default: none) -- with a later TRUTH_UNTIL this makes a RULER set, never one to fit on
    TRUTH_SHARD   games a shard (default 100); one process works a shard, so small sets want small shards
    TRUTH_PLAYER  a player id: only games this player is in (a ruler set of one team's games)
    TRUTH_TEST    a folder of replays (ID.json with frames) whose games must stay out: the test set

The shards are sprint.data.build_dataset's (same rows, same arrays) plus ``legal_truth``: for every entry of
``legal_flat`` the mover's win probability after that move in steps of 1/250, 255 where it is not judged.
The judge is the one of the offline tests (enginebelief-2026-12-03/e1x.py): a move that leaves the mover's
king to be taken is worth 0; otherwise Stockfish on the true position (all of chess's moves in one search,
MultiPV), centipawns turned into win probability by the same curve.  Where the other king can be taken, taking
it is worth 1 and the other moves are not judged (no position for an engine).  Of promotions to one square,
the queen's.  A move the fog rules allow and chess does not (castling out of check) is judged by a search of
the position after it.

Which games: both teams rated TRUTH_MIN or more, played on TRUTH_UNTIL or before -- every model the bot carries
was fitted on games to 2026-11-20 and the test games (our own ladder games from 2026-11-21 on) come after --
twelve moves or more, no game twice by its move list (deterministic bots repeat whole games), and no game
whose moves are those of a test game.  The choice is written to OUT_DIR/selection.json and reused by a rerun,
which skips the shards that are there.  One-off script of the truth-head phase (train-2026-12-04).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import chess
import chess.engine
import numpy as np

from sprint.data import features as F
from sprint.data.build_dataset import _concatenate, _walk, encode_game, game_index_for, load_teams
from sprint.data.replay_store import _shard_paths, iter_shard_records
from sprint.starter_rules import fow_moves

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1x import SF, king_lost, wp  # noqa: E402 - the offline judge's own rules

TRUTH_STEPS, TRUTH_UNKNOWN = F.TRUTH_STEPS, F.TRUTH_UNKNOWN
GAMES_A_SHARD = 100
MIN_MOVES = 12
FITTED_UNTIL = "2026-11-20"   # the last day any model in the bot saw


class Fish:
    """One Stockfish process; a position it refuses restarts it and counts as no answer."""

    def __init__(self, depth: int, nodes: int) -> None:
        self.depth, self.nodes = depth, nodes
        self.engine = None
        self.start()

    def start(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(SF)
        self.engine.configure({"Threads": 1, "Hash": 16})

    def restart(self) -> None:
        self.quit()
        self.start()

    def _limit(self, depth: int) -> chess.engine.Limit:
        return chess.engine.Limit(depth=depth, nodes=self.nodes or None)

    def multi(self, board: chess.Board) -> dict[str, int] | None:
        """{uci: centipawns for the mover} for chess's moves; None if the engine gave no answer."""
        count = board.legal_moves.count()
        if not count:
            return {}
        try:
            infos = self.engine.analyse(chess.Board(board.fen()), self._limit(self.depth), multipv=count)
        except Exception:  # noqa: BLE001 - an illegal position or a dead engine
            self.restart()
            return None
        return {info["pv"][0].uci(): info["score"].pov(board.turn).score(mate_score=10000) for info in infos if info.get("pv")}

    def single(self, board: chess.Board) -> int | None:
        try:
            info = self.engine.analyse(chess.Board(board.fen()), self._limit(max(1, self.depth - 1)))
        except Exception:  # noqa: BLE001
            self.restart()
            return None
        return info["score"].pov(board.turn).score(mate_score=10000)

    def quit(self) -> None:
        try:
            self.engine.quit()
        except Exception:  # noqa: BLE001
            pass


def truth_of(board: chess.Board, fish: Fish) -> dict[int, int]:
    """{policy index: label byte} for the mover's moves on the true ``board``."""
    mover = board.turn
    their_king = board.king(not mover)
    takes_king = their_king is not None and board.is_attacked_by(mover, their_king)
    scores = None if takes_king or their_king is None else fish.multi(board)
    out: dict[int, int] = {}
    for move in fow_moves(board):
        index = F.policy_index(move.from_square, move.to_square, mover)
        if index in out and move.promotion != chess.QUEEN:   # of the promotions to a square, the queen's
            continue
        if their_king is None:
            value = TRUTH_UNKNOWN
        elif takes_king:
            value = TRUTH_STEPS if move.to_square == their_king else TRUTH_UNKNOWN
        elif king_lost(board, move):
            value = 0
        elif scores is not None and move.uci() in scores:
            value = round(TRUTH_STEPS * wp(scores[move.uci()]))
        else:   # the fog rules' move, not chess's (or no answer for the position): the position after it
            after = board.copy(stack=False)
            after.push(move)
            cp = fish.single(after) if after.king(not mover) is not None else None
            value = TRUTH_UNKNOWN if cp is None else round(TRUTH_STEPS * (1.0 - wp(cp)))
        out[index] = value
    return out


def label_game(record: dict[str, Any], teams: dict[str, int], fish: Fish) -> dict[str, np.ndarray]:
    """build_dataset's arrays for the game, and ``legal_truth`` entry for entry with its ``legal_flat``."""
    arrays = encode_game(record, game_index_for(record["id"]), teams)
    flat, pointer = arrays["legal_flat"], arrays["legal_ptr"]
    truth = np.full(len(flat), TRUTH_UNKNOWN, dtype=np.uint8)
    for ply, (board, _, move) in enumerate(_walk(record["moves"])):
        if move is None:
            break
        values = truth_of(board, fish)
        entries = flat[pointer[ply]:pointer[ply + 1]]
        if sorted(values) != [int(index) for index in entries]:
            raise ValueError(f"ply {ply}: the judged moves are not the encoded ones")
        truth[pointer[ply]:pointer[ply + 1]] = [values[int(index)] for index in entries]
    arrays["legal_truth"] = truth
    return arrays


def _job(args: tuple[int, list[dict[str, Any]], dict[str, int], str, int, int]) -> dict[str, Any]:
    number, records, teams, out_dir, depth, nodes = args
    started = time.time()
    games, ids, errors = [], [], []
    fish = Fish(depth, nodes)   # one for the shard, and quit with it: a worker holding an engine cannot exit
    try:
        for record in records:
            try:
                games.append(label_game(record, teams, fish))
                ids.append(record["id"])
            except (ValueError, KeyError, IndexError) as error:
                errors.append(f"{record.get('id', '?')}: {type(error).__name__}: {error}")
    finally:
        fish.quit()
    summary = {"shard": number, "games": len(games), "errors": errors, "samples": 0, "entries": 0, "judged": 0, "seconds": 0.0}
    if games:
        arrays = _concatenate(games)
        arrays["g_id"] = np.asarray(ids)
        arrays["feature_version"] = np.asarray(F.FEATURE_VERSION)
        target = Path(out_dir) / f"ds-{number:05d}.npz"
        temp = target.with_name("tmp-" + target.name)   # must not match the ds-*.npz pattern
        np.savez_compressed(temp, **arrays)
        os.replace(temp, target)
        summary.update(samples=int(len(arrays["ply"])), entries=int(len(arrays["legal_truth"])),
                       judged=int((arrays["legal_truth"] != TRUTH_UNKNOWN).sum()))
    summary["seconds"] = time.time() - started
    return summary


def moves_key(moves: list[str]) -> str:
    return hashlib.sha256(" ".join(moves).encode()).hexdigest()[:24]


def select(replays: Path, leaderboard: Path, games: int, floor: float, until: str, test: Path | None, since: str = "",
           only: str = "") -> list[str]:
    """The ids of the games to label, newest first."""
    board = json.loads(leaderboard.read_text())
    rating = {player["id"]: float(player["rating"]) for player in board["players"] if player.get("rating") is not None}
    barred_ids: set[str] = set()
    barred_moves: set[str] = set()
    for path in sorted(test.glob("*.json")) if test is not None else ():
        frames = json.loads(path.read_text()).get("frames") or []
        barred_ids.add(path.stem)
        barred_moves.add(moves_key([frame["move"] for frame in frames[1:]]))
    found: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    seen_moves: set[str] = set(barred_moves)
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            moves, day = record.get("moves") or [], str(record.get("createdAt") or "")
            if (len(moves) < MIN_MOVES or not day or day[:10] > until or day[:10] < since or record["id"] in seen_ids or record["id"] in barred_ids
                    or record.get("result") not in ("1-0", "0-1", "1/2-1/2")
                    or (only and only not in (record.get("whitePlayerId"), record.get("blackPlayerId")))
                    or min(rating.get(record.get("whitePlayerId"), 0.0), rating.get(record.get("blackPlayerId"), 0.0)) < floor):
                continue
            key = moves_key(moves)
            if key in seen_moves:
                continue
            seen_ids.add(record["id"])
            seen_moves.add(key)
            found.append((day, record["id"]))
    found.sort(reverse=True)
    return [game for _, game in found[:games]]


def main() -> None:
    replays, out_dir, leaderboard = (Path(arg).expanduser() for arg in sys.argv[1:4])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 88
    games = int(os.environ.get("TRUTH_GAMES", 20000))
    depth, nodes = int(os.environ.get("TRUTH_DEPTH", 8)), int(os.environ.get("TRUTH_NODES", 0))
    floor, until = float(os.environ.get("TRUTH_MIN", 1700)), os.environ.get("TRUTH_UNTIL", FITTED_UNTIL)
    since, a_shard = os.environ.get("TRUTH_SINCE", ""), int(os.environ.get("TRUTH_SHARD", GAMES_A_SHARD))
    only = os.environ.get("TRUTH_PLAYER", "")
    test = Path(os.environ["TRUTH_TEST"]).expanduser() if os.environ.get("TRUTH_TEST") else None
    if SF is None:
        raise SystemExit("no stockfish on this machine")
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = out_dir / "selection.json"
    if chosen.exists():
        selection = json.loads(chosen.read_text())
    else:
        selection = {"games": select(replays, leaderboard, games, floor, until, test, since, only), "until": until, "since": since, "player": only,
                     "engine": SF, "min_rating": floor,
                     "depth": depth, "nodes": nodes, "leaderboard": leaderboard.name, "test": str(test) if test else None}
        chosen.write_text(json.dumps(selection) + "\n")
    if (selection["depth"], selection["nodes"]) != (depth, nodes):
        raise SystemExit(f"{chosen} was made for depth {selection['depth']} / nodes {selection['nodes']}")
    wanted = {game: place for place, game in enumerate(selection["games"])}
    records: dict[str, dict[str, Any]] = {}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            if record.get("id") in wanted and record["id"] not in records:
                records[record["id"]] = record
    ordered = [records[game] for game in selection["games"] if game in records]
    teams_path = out_dir / "teams.json"
    teams: dict[str, int] = json.loads(teams_path.read_text()) if teams_path.exists() else load_teams(replays)
    teams_path.write_text(json.dumps(teams, indent=1) + "\n")
    jobs = [(number, ordered[start:start + a_shard], teams, str(out_dir), depth, nodes)
            for number, start in enumerate(range(0, len(ordered), a_shard))
            if not (out_dir / f"ds-{number:05d}.npz").exists()]
    days = sorted(str(record.get("createdAt"))[:10] for record in ordered)
    print(f"{len(ordered)} games ({days[0] if days else '-'} .. {days[-1] if days else '-'}), {len(jobs)} shards to do with {workers} workers;"
          f" depth {depth}, nodes {nodes or 'no cap'}; {SF}", flush=True)
    started = time.time()
    totals = {"games": 0, "samples": 0, "entries": 0, "judged": 0, "errors": 0}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_job, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            summary = future.result()
            for key in ("games", "samples", "entries", "judged"):
                totals[key] += summary[key]
            totals["errors"] += len(summary["errors"])
            for error in summary["errors"][:3]:
                print("  ", error, flush=True)
            print(f"{count}/{len(jobs)} shard {summary['shard']}: {summary['games']} games, {summary['samples']} positions in {summary['seconds']:.0f} s"
                  f" | {totals['samples']} positions, {totals['judged']} of {totals['entries']} moves judged, {totals['errors']} games dropped,"
                  f" {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
