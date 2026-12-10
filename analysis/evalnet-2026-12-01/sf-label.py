#!/usr/bin/env python3
"""Stockfish's score for the rows of the evaluation's fitting data (sprint.data.build_positions).

    python sf-label.py DATA_DIR OUT_DIR [--depth 8] [--every 1] [--workers 90] [--stockfish PATH] [--limit-shards N]

For each DATA_DIR/pos-XXXXX.npz writes OUT_DIR/sf-XXXXX.npy: one int16 per row, centipawns for the
side to move after a search of that depth (depth 0: the static evaluation, no search), cut to
+-MATE; NONE where there is no score -- rows chess does not allow (the mover could take the king,
impossible checks), rows with no legal move, and rows skipped by --every (row index % EVERY != 0).
A row's board is given from the mover's side, so Stockfish always sees the mover as White; castling
rights and en-passant squares are not in the rows and are left out.  A shard whose output exists
is skipped, so the run can be restarted.  One-off analysis script, not repository code.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

NONE = 32767
MATE = 3000
CHUNK = 20000  # rows a worker takes at a time
SYMBOLS = ".PNBRQKpnbrqk"  # by board code: empty, the mover's pawn..king, the other side's


def fen_of(codes: np.ndarray) -> str:
    """The row's position with the mover as White to move."""
    ranks = []
    for rank in range(7, -1, -1):
        text, empty = "", 0
        for code in codes[rank * 8:rank * 8 + 8]:
            if code == 0:
                empty += 1
                continue
            text += (str(empty) if empty else "") + SYMBOLS[code]
            empty = 0
        ranks.append(text + (str(empty) if empty else ""))
    return "/".join(ranks) + " w - - 0 1"


class Stockfish:
    """One engine process spoken to in UCI over pipes."""

    def __init__(self, path: str, hash_mb: int = 16) -> None:
        self.process = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self._send("uci")
        self._until("uciok")
        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {hash_mb}")
        self._send("isready")
        self._until("readyok")

    def _send(self, line: str) -> None:
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def _until(self, start: str) -> list[str]:
        lines = []
        for line in self.process.stdout:
            lines.append(line)
            if line.startswith(start):
                return lines
        raise RuntimeError(f"stockfish ended before {start!r}")

    def score(self, fen: str, depth: int) -> int | None:
        """Centipawns for the side to move; None when the engine gives no score."""
        self._send(f"position fen {fen}")
        if depth == 0:
            self._send("eval")
            final = self._until("Final evaluation")[-1].split()
            try:
                return max(-MATE, min(MATE, round(100 * float(final[2]))))
            except (IndexError, ValueError):  # "Final evaluation: none (in check)"
                return None
        self._send(f"go depth {depth}")
        exact = bound = None
        for line in self._until("bestmove"):
            words = line.split()
            if "score" not in words:
                continue
            at = words.index("score")
            value = int(words[at + 2])
            if words[at + 1] == "mate":
                value = MATE if value > 0 else -MATE
            value = max(-MATE, min(MATE, value))
            if "lowerbound" in words or "upperbound" in words:
                bound = value
            else:
                exact = value
        return exact if exact is not None else bound

    def close(self) -> None:
        try:
            self._send("quit")
            self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


_ENGINE: Stockfish | None = None


def label(job: tuple[str, int, int, int, int, str]) -> tuple[str, int, np.ndarray]:
    """Scores of rows [start, stop) of one shard."""
    global _ENGINE
    path, start, stop, depth, every, stockfish = job
    if _ENGINE is None:
        _ENGINE = Stockfish(stockfish)
    with np.load(path) as shard:
        boards = shard["board"][start:stop]
    out = np.full(len(boards), NONE, dtype=np.int16)
    seen: dict[bytes, int] = {}  # openings and copied games repeat
    for index, codes in enumerate(boards):
        if (start + index) % every:
            continue
        key = codes.tobytes()
        if key not in seen:
            fen = fen_of(codes)
            board = chess.Board(fen)
            score = None
            if board.status() == chess.STATUS_VALID and any(board.generate_legal_moves()):
                score = _ENGINE.score(fen, depth)
            seen[key] = NONE if score is None else score
        out[index] = seen[key]
    return path, start, out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=90)
    parser.add_argument("--stockfish", default="stockfish")
    parser.add_argument("--limit-shards", type=int, default=None)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, sizes = [], {}
    for path in sorted(args.data.glob("pos-*.npz"))[:args.limit_shards]:
        if (args.out / path.name.replace("pos-", "sf-").replace(".npz", ".npy")).exists():
            continue
        with np.load(path) as shard:
            sizes[str(path)] = len(shard["result"])
        jobs += [(str(path), start, min(start + CHUNK, sizes[str(path)]), args.depth, args.every, args.stockfish)
                 for start in range(0, sizes[str(path)], CHUNK)]
    print(f"{len(sizes)} shards, {sum(sizes.values())} rows, {len(jobs)} chunks, depth {args.depth}, "
          f"every {args.every}", flush=True)
    parts: dict[str, dict[int, np.ndarray]] = {path: {} for path in sizes}
    began, done, scored = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path, start, scores in pool.map(label, jobs, chunksize=1):
            parts[path][start] = scores
            done += len(scores)
            scored += int((scores != NONE).sum())
            if sum(len(part) for part in parts[path].values()) == sizes[path]:
                whole = np.concatenate([parts[path][key] for key in sorted(parts[path])])
                name = Path(path).name.replace("pos-", "sf-").replace(".npz", ".npy")
                np.save(args.out / (name + ".tmp.npy"), whole)
                (args.out / (name + ".tmp.npy")).rename(args.out / name)
                del parts[path]
                print(f"{name}: {len(whole)} rows; {done} done, {scored} scored, "
                      f"{done / max(time.time() - began, 1e-9):.0f} rows/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
