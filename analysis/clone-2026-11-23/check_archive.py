#!/usr/bin/env python3
"""Compare a team's game file (leader-2026-11-22/<team>.jsonl) with the replay archive.

    cd ~/fow-sprint/repo && CLONE_TEAM=kv PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/check_archive.py

Reads every compact shard once, keeps the games the team played (by team name or player id), and
reports: games in one source but not the other, and for the shared ones whether the moves, result,
creation time and the team's version agree.  Also writes the per-version table of the game file.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import gglib
from sprint.data.replay_store import _shard_paths, iter_shard_records

ARCHIVE = gglib.ROOT / "data/replays"


def fingerprint(record: dict[str, Any], side: str) -> tuple[str, str, str, int]:
    moves = hashlib.blake2b(" ".join(record["moves"]).encode(), digest_size=8).hexdigest()
    return moves, record["result"], record["createdAt"], int(record[f"{side}Version"] or 0)


def main() -> int:
    ours: dict[str, tuple[str, str, str, int]] = {}
    sides: dict[str, str] = {}
    names: Counter[str] = Counter()
    player_ids: Counter[str] = Counter()
    versions: dict[int, dict[str, Any]] = {}
    with gglib.GAMES.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            side = record["side"]
            ours[record["id"]] = fingerprint(record, side)
            sides[record["id"]] = side
            names[record[side]] += 1
            player_ids[record[f"{side}PlayerId"]] += 1
            plies = len(record["moves"])
            row = versions.setdefault(ours[record["id"]][3], {"games": 0, "decisions": 0, "first": record["createdAt"], "last": record["createdAt"]})
            row["games"] += 1
            row["decisions"] += (plies + 1) // 2 if side == "white" else plies // 2
            row["first"], row["last"] = min(row["first"], record["createdAt"]), max(row["last"], record["createdAt"])
    (gglib.RUNS / "versions.json").write_text(json.dumps(
        {"source": str(gglib.GAMES), "games": len(ours), "decisions": sum(row["decisions"] for row in versions.values()),
         "by_version": {str(version): versions[version] for version in sorted(versions)}}, indent=1) + "\n")
    name, player_id = names.most_common(1)[0][0], player_ids.most_common(1)[0][0]

    archive: dict[str, tuple[str, str, str, int]] = {}
    both_sides = 0
    shards = _shard_paths(ARCHIVE, "compact")
    total = 0
    for path in shards:
        for record in iter_shard_records(path):
            total += 1
            white = record.get("white") == name or record.get("whitePlayerId") == player_id
            black = record.get("black") == name or record.get("blackPlayerId") == player_id
            if not (white or black) or not record.get("moves"):
                continue
            both_sides += white and black
            archive.setdefault(record["id"], fingerprint(record, "white" if white else "black"))
    shared = set(ours) & set(archive)
    only_file = sorted(set(ours) - set(archive))
    only_archive = sorted(set(archive) - set(ours))
    differ = {"moves": 0, "result": 0, "createdAt": 0, "version": 0}
    for game_id in shared:
        for index, key in enumerate(differ):
            differ[key] += ours[game_id][index] != archive[game_id][index]
    last_file = max(value[2] for value in ours.values())
    report = {
        "team": name, "player_id": player_id, "names_in_file": dict(names), "player_ids_in_file": dict(player_ids),
        "archive_shards": len(shards), "archive_games_read": total,
        "file_games": len(ours), "archive_games_of_team": len(archive), "shared": len(shared),
        "in_file_not_in_archive": len(only_file), "in_archive_not_in_file": len(only_archive),
        "in_archive_not_in_file_created_after_last_file_game": sum(archive[game_id][2] > last_file for game_id in only_archive),
        "in_archive_not_in_file_by_version": dict(sorted(Counter(archive[game_id][3] for game_id in only_archive).items())),
        "archive_games_with_team_on_both_sides": int(both_sides),
        "shared_games_differing": differ,
        "examples_in_file_not_in_archive": only_file[:5], "examples_in_archive_not_in_file": only_archive[:5],
    }
    (gglib.RUNS / "archive-check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
