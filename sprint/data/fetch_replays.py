#!/usr/bin/env python3
"""Archive the public arena replays, politely and resumably.

    python -m sprint.data.fetch_replays --out ~/fow-sprint/data/replays

The arena publishes every game at ``/api/games/<id>`` and a newest-first list at
``/api/games``.  This tool walks the list, downloads each replay once, and stores
the compact form described in :mod:`sprint.data.replay_store` (plus ~1% raw
replays for engine cross-checks).  It is safe to stop and restart at any time.

It is someone else's server: requests are globally rate limited, ``Retry-After``
is honoured, the rate is lowered after a 429, and the run aborts instead of
hammering when requests keep failing.
"""
from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import logging
import os
import random
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from sprint.data.replay_store import (
    ReplayFormatError,
    ShardWriter,
    compact_record,
    is_raw_sample,
    scan_done_ids,
)

LOG = logging.getLogger("fetch_replays")

ARENA_HOST = "6s890.lids.mit.edu"
USER_AGENT = "fow-replay-archiver/0.1 (6.7980 student team; rate-limited, resumable)"
PAGE_LIMIT = 50
MAX_ATTEMPTS = 6
ABORT_AFTER_CONSECUTIVE_FAILURES = 30
MIN_RATE = 1.0
RECOVER_AFTER_SUCCESSES = 2000
FLUSH_EVERY = 200
PROGRESS_SECONDS = 60.0


class FetchError(RuntimeError):
    """A request failed for good (after retries)."""


class AbortRun(RuntimeError):
    """Too many requests are failing; stop instead of hammering the server."""


class TokenBucket:
    """Thread-safe pacing: at most ``rate`` acquisitions per second on average."""

    def __init__(
        self,
        rate: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self._interval = 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last_slot: float | None = None

    @property
    def rate(self) -> float:
        return 1.0 / self._interval

    def set_rate(self, rate: float) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        with self._lock:
            self._interval = 1.0 / rate

    def pause(self, seconds: float) -> None:
        """Make every thread wait at least ``seconds`` before its next request."""
        with self._lock:
            resume = self._clock() + seconds - self._interval
            self._last_slot = resume if self._last_slot is None else max(self._last_slot, resume)

    def acquire(self) -> None:
        with self._lock:
            now = self._clock()
            slot = now if self._last_slot is None else max(self._last_slot + self._interval, now)
            self._last_slot = slot
        delay = slot - now
        if delay > 0:
            self._sleep(delay)


@dataclass(frozen=True)
class IndexState:
    """How far the newest-first walk of the game list has reached."""

    tail_cursor: str | None = None
    tail_done: bool = False

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> IndexState:
        return cls(tail_cursor=data.get("tail_cursor"), tail_done=bool(data.get("tail_done", False)))


@dataclass(frozen=True)
class IndexPage:
    """Games first seen on one list page, and the state to save once they are stored."""

    games: tuple[dict[str, Any], ...]
    state: IndexState


def walk_index(
    fetch_page: Callable[[str | None], dict[str, Any]],
    known: set[str],
    state: IndexState,
) -> Iterator[IndexPage]:
    """Yield unseen games newest first, resuming where an earlier walk stopped.

    A resumed walk first reads from the head until it meets games it already
    knows (collecting what was played meanwhile), then jumps to the saved tail
    cursor.  The caller must store ``page.games`` *before* saving ``page.state``;
    that ordering makes a crash at any point lose nothing.
    """
    first_walk = state.tail_cursor is None and not state.tail_done
    in_tail = first_walk
    cursor: str | None = None
    while True:
        page = fetch_page(cursor)
        games = page.get("games") or []
        next_cursor = page.get("nextCursor")
        fresh = tuple(game for game in games if game["id"] not in known)
        if next_cursor is not None and next_cursor == cursor:
            raise RuntimeError(f"the game list cursor did not advance: {cursor!r}")
        if in_tail:
            state = replace(state, tail_cursor=next_cursor, tail_done=next_cursor is None)
            yield IndexPage(fresh, state)
            if next_cursor is None:
                return
            cursor = next_cursor
            continue
        # Head phase of a resumed walk: catch up on games played since last time.
        if fresh:
            yield IndexPage(fresh, state)
            if next_cursor is not None:
                cursor = next_cursor
                continue
        if state.tail_done:
            return
        in_tail = True
        cursor = state.tail_cursor


class ArenaClient:
    """One keep-alive HTTPS connection with pacing, retries and failure accounting."""

    _failures_lock = threading.Lock()
    _consecutive_failures = 0
    _successes_since_slowdown = 0

    def __init__(self, bucket: TokenBucket, host: str = ARENA_HOST, max_rate: float | None = None) -> None:
        self._bucket = bucket
        self._host = host
        self._max_rate = bucket.rate if max_rate is None else max_rate
        self._conn: http.client.HTTPSConnection | None = None

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _record(self, ok: bool) -> None:
        cls = type(self)
        with cls._failures_lock:
            cls._consecutive_failures = 0 if ok else cls._consecutive_failures + 1
            if cls._consecutive_failures >= ABORT_AFTER_CONSECUTIVE_FAILURES:
                raise AbortRun(f"{cls._consecutive_failures} consecutive request failures")
            if ok:
                cls._successes_since_slowdown += 1
                if cls._successes_since_slowdown >= RECOVER_AFTER_SUCCESSES and self._bucket.rate < self._max_rate:
                    cls._successes_since_slowdown = 0
                    self._bucket.set_rate(min(self._max_rate, self._bucket.rate * 1.15))

    def _slow_down(self, retry_after: float) -> None:
        cls = type(self)
        with cls._failures_lock:
            cls._successes_since_slowdown = 0
        slower = min(self._bucket.rate, max(MIN_RATE, self._bucket.rate * 0.7))
        LOG.warning("429 from server; continuing at %.2f req/s after %.0f s", slower, retry_after)
        self._bucket.set_rate(slower)
        self._bucket.pause(retry_after)

    def _request(self, path: str) -> tuple[int, dict[str, str], bytes]:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(self._host, timeout=30)
        self._conn.request("GET", path, headers={"Accept": "application/json", "User-Agent": USER_AGENT})
        response = self._conn.getresponse()
        body = response.read()
        return response.status, {k.lower(): v for k, v in response.getheaders()}, body

    def get_json(self, path: str) -> dict[str, Any]:
        last_error = "no attempt made"
        for attempt in range(MAX_ATTEMPTS):
            self._bucket.acquire()
            try:
                status, headers, body = self._request(path)
            except (OSError, http.client.HTTPException) as error:
                self.close()
                last_error = f"{type(error).__name__}: {error}"
                self._record(ok=False)
                time.sleep(min(60.0, 2.0**attempt) + random.random())
                continue
            if status == 200:
                try:
                    data = json.loads(body)
                except ValueError:  # includes JSONDecodeError and bad UTF-8
                    data = None
                if isinstance(data, dict):
                    self._record(ok=True)
                    return data
                last_error = "HTTP 200 without a JSON object"
                self._record(ok=False)
                time.sleep(min(60.0, 2.0**attempt) + random.random())
                continue
            last_error = f"HTTP {status}"
            if status == 404:
                self._record(ok=True)  # the server answered; the game is just gone
                raise FetchError(f"{path}: not found")
            self._record(ok=False)
            wait = min(60.0, 2.0**attempt) + random.random()
            if status == 429:
                try:
                    wait = max(wait, float(headers.get("retry-after", "0")))
                except ValueError:
                    pass
                self._slow_down(wait)
            elif 400 <= status < 500:
                raise FetchError(f"{path}: HTTP {status}")
            time.sleep(wait)
        raise FetchError(f"{path}: gave up after {MAX_ATTEMPTS} attempts ({last_error})")


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(temp, path)


def _load_index(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.endswith("\n"):
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    LOG.warning("ignoring a damaged index line")
    return entries


class Archiver:
    """Coordinates one indexer thread and several fetch workers."""

    def __init__(self, out: Path, rate: float, workers: int, max_games: int | None) -> None:
        self._out = out
        self._workers = workers
        self._max_games = max_games
        self._bucket = TokenBucket(rate)
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._lock = threading.Lock()
        self._pending: deque[str] = deque()
        self._queued: set[str] = set()
        self._index_finished = False
        self._fetched = 0
        self._skipped = 0
        self._odd = 0
        self._max_rate = rate
        out.mkdir(parents=True, exist_ok=True)
        self._lock_file = (out / ".lock").open("w")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self._lock_file.close()
            raise RuntimeError(f"another fetcher is already using {out}") from error
        self._index_path = out / "index.jsonl"
        self._state_path = out / "state.json"
        self._done = scan_done_ids(out, "compact") | scan_done_ids(out, "odd")
        index = _load_index(self._index_path)
        self._known = {entry["id"] for entry in index}
        backlog = sorted(
            (entry for entry in index if entry["id"] not in self._done),
            key=lambda entry: entry.get("createdAt") or "",
            reverse=True,
        )
        for entry in backlog:
            self._enqueue(entry["id"])
        state_data = json.loads(self._state_path.read_text()) if self._state_path.exists() else {}
        self._state = IndexState.from_json(state_data)
        self._compact = ShardWriter(out, "compact")
        self._raw = ShardWriter(out, "raw")
        self._odd_writer = ShardWriter(out, "odd")
        LOG.info(
            "resuming: %d indexed, %d archived, %d queued, index tail done=%s",
            len(self._known), len(self._done), len(self._pending), self._state.tail_done,
        )

    def stop(self) -> None:
        self._stop.set()

    def close(self) -> None:
        """Finish the shards and release the directory for another run."""
        with self._lock:
            for writer in (self._compact, self._raw, self._odd_writer):
                writer.close()
        if not self._lock_file.closed:
            fcntl.flock(self._lock_file, fcntl.LOCK_UN)
            self._lock_file.close()

    def _enqueue(self, game_id: str) -> None:
        if game_id not in self._queued and game_id not in self._done:
            self._queued.add(game_id)
            self._pending.append(game_id)

    def _limit_reached(self) -> bool:
        return self._max_games is not None and self._fetched >= self._max_games

    def _fail(self, error: BaseException) -> None:
        with self._lock:
            if self._error is None:
                self._error = error
        self._stop.set()

    def _run_indexer(self) -> None:
        client = ArenaClient(self._bucket, max_rate=self._max_rate)

        def fetch_page(cursor: str | None) -> dict[str, Any]:
            query = {"limit": PAGE_LIMIT, "sort": "played", "order": "desc"}
            if cursor:
                query["cursor"] = cursor
            return client.get_json("/api/games?" + urlencode(query))

        try:
            with self._index_path.open("a", encoding="utf-8") as handle:
                for page in walk_index(fetch_page, self._known, self._state):
                    if self._stop.is_set():
                        return
                    for game in page.games:
                        handle.write(json.dumps(game, separators=(",", ":")) + "\n")
                    handle.flush()
                    with self._lock:
                        for game in page.games:
                            self._known.add(game["id"])
                            self._enqueue(game["id"])
                        self._state = page.state
                    _write_json_atomic(self._state_path, page.state.to_json())
            with self._lock:
                self._index_finished = True
            LOG.info("index walk finished: %d games known", len(self._known))
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            self._fail(error)
        finally:
            client.close()

    def _store(self, game_id: str, raw: dict[str, Any]) -> None:
        try:
            record = compact_record(raw)
        except ReplayFormatError as error:
            LOG.warning("game %s has an unexpected structure (%s); keeping it raw", game_id, error)
            with self._lock:
                self._odd_writer.write({**raw, "id": game_id})
                self._odd_writer.flush()
                self._odd += 1
                self._done.add(game_id)
            return
        with self._lock:
            self._compact.write(record)
            if is_raw_sample(game_id):
                self._raw.write(raw)
            self._done.add(game_id)
            self._fetched += 1
            if self._fetched % FLUSH_EVERY == 0:
                self._compact.flush()
                self._raw.flush()

    def _run_worker(self) -> None:
        client = ArenaClient(self._bucket, max_rate=self._max_rate)
        try:
            while not self._stop.is_set():
                with self._lock:
                    if self._limit_reached():
                        return
                    game_id = self._pending.popleft() if self._pending else None
                    finished = self._index_finished
                if game_id is None:
                    if finished:
                        return
                    time.sleep(0.5)
                    continue
                try:
                    raw = client.get_json(f"/api/games/{game_id}")
                except FetchError as error:
                    LOG.warning("skipping for this run: %s", error)
                    with self._lock:
                        self._skipped += 1
                    continue
                if raw.get("id") != game_id:
                    LOG.warning("game %s returned a different id; skipping", game_id)
                    continue
                self._store(game_id, raw)
        except BaseException as error:  # noqa: BLE001 - reported by the main thread
            self._fail(error)
        finally:
            client.close()

    def _progress(self, started: float) -> dict[str, Any]:
        with self._lock:
            elapsed = max(1e-9, time.monotonic() - started)
            return {
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "indexed": len(self._known),
                "archived_total": len(self._done),
                "fetched_this_run": self._fetched,
                "queued": len(self._pending),
                "skipped_this_run": self._skipped,
                "odd_this_run": self._odd,
                "index_tail_done": self._state.tail_done,
                "rate_limit_req_s": round(self._bucket.rate, 2),
                "fetch_per_s_this_run": round(self._fetched / elapsed, 2),
            }

    def run(self) -> int:
        started = time.monotonic()
        threads = [threading.Thread(target=self._run_indexer, name="indexer", daemon=True)]
        threads += [
            threading.Thread(target=self._run_worker, name=f"worker-{n}", daemon=True)
            for n in range(self._workers)
        ]
        for thread in threads:
            thread.start()
        workers = threads[1:]
        last_report = 0.0
        try:
            while any(thread.is_alive() for thread in workers):
                if self._limit_reached():
                    self._stop.set()
                if time.monotonic() - last_report >= PROGRESS_SECONDS:
                    progress = self._progress(started)
                    _write_json_atomic(self._out / "progress.json", progress)
                    LOG.info("progress %s", json.dumps(progress, separators=(",", ":")))
                    last_report = time.monotonic()
                time.sleep(1.0)
        finally:
            self._stop.set()
            for thread in threads:
                thread.join(timeout=40)
            self.close()
            complete = self._error is None and self._index_finished and not self._pending
            progress = {**self._progress(started), "finished": complete}
            _write_json_atomic(self._out / "progress.json", progress)
            LOG.info("final %s", json.dumps(progress, separators=(",", ":")))
        if self._error is not None:
            LOG.error("stopped on error: %s: %s", type(self._error).__name__, self._error)
            return 2
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=5.0, help="max requests per second, all threads")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-games", type=int, default=None, help="stop after this many new replays")
    args = parser.parse_args()
    if not 0 < args.rate <= 10:
        parser.error("--rate must be in (0, 10]")
    if not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    archiver = Archiver(args.out.expanduser(), args.rate, args.workers, args.max_games)
    signal.signal(signal.SIGTERM, lambda *_: archiver.stop())
    signal.signal(signal.SIGINT, lambda *_: archiver.stop())
    return archiver.run()


if __name__ == "__main__":
    raise SystemExit(main())
