#!/usr/bin/env python3
"""Add a handful of named games to the archive (our own new ladder games) and leave the backlog where it is.

    PYTHONPATH=~/fow-sprint/repo python fetch_own.py REPLAYS GAMES_JSON [RATE=1]

GAMES_JSON is a list of games as the public list gives them (each with an "id").  Those the archive does not
hold are fetched one after another through the archive's own fetcher: same rate limiter, same compact store,
same lock on the folder.  The game index is not touched (a later walk of the list must still meet the games in
between, see index_new.py).  One-off script.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from sprint.data.fetch_replays import Archiver


def main() -> None:
    out, listed = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    wanted = [str(game["id"]) for game in json.loads(listed.read_text())]
    archiver = Archiver(out, rate, 1, None)
    try:
        todo = [game for game in wanted if game not in archiver._done]
        with archiver._lock:
            archiver._pending.clear()
            archiver._queued.clear()
            for game in todo:
                archiver._enqueue(game)
            archiver._index_finished = True                # no list walk: the worker ends with its queue
        archiver._run_worker()
        held = sum(game in archiver._done for game in wanted)
    finally:
        archiver.close()
    if archiver._error is not None:
        raise SystemExit(f"the fetch failed: {type(archiver._error).__name__}: {archiver._error}")
    print(f"{len(wanted)} games named, {len(todo)} were missing, {archiver._fetched} fetched, {archiver._skipped} skipped;"
          f" the archive now holds {held} of them")


if __name__ == "__main__":
    main()
