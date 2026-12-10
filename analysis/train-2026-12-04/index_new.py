#!/usr/bin/env python3
"""Bring the archive's game LIST up to date without fetching a single replay.

    PYTHONPATH=~/fow-sprint/repo python index_new.py ~/fow-sprint/data/replays [RATE=2]

sprint.data.fetch_replays walks the list and fetches replays at the same time, and a run cut short by
--max-games stops the walk with it; the archive's tail being done, the next run would then stop at the first
page it knows and never list the games in between.  So the list is walked to its end here first (50 games a
request); the fetcher's chunks (chunk.sh) then only work off the backlog, newest first.  One-off script.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from sprint.data.fetch_replays import Archiver


def main() -> None:
    out = Path(sys.argv[1]).expanduser()
    rate = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    archiver = Archiver(out, rate, 1, None)
    try:
        archiver._run_indexer()
    finally:
        archiver.close()
    if archiver._error is not None:
        raise SystemExit(f"the list walk failed: {type(archiver._error).__name__}: {archiver._error}")
    print(f"{len(archiver._known)} games listed, {len(archiver._pending)} of them not fetched yet")


if __name__ == "__main__":
    main()
