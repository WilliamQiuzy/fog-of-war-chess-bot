"""Nodes and agreement of the search variants on positions from real games (run with PYTHONPATH=. from the repo)."""
import json, sys, time, random
from pathlib import Path
import chess
from sprint.search.pywrap import debug_search
from sprint.starter_rules import FowBoard

def positions(folder: Path, count: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    files = sorted(folder.glob("pair*-a?.json"))
    rng.shuffle(files)
    fens = []
    for path in files:
        game = json.loads(path.read_text())
        moves = [frame["move"] for frame in game["frames"][1:]]
        if len(moves) < 30:
            continue
        cut = rng.randrange(12, len(moves) - 6)
        board = FowBoard()
        for uci in moves[:cut]:
            board.push(chess.Move.from_uci(uci))
        fens.append(board.fen())
        if len(fens) == count:
            break
    return fens

folder, count, depth = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fens = positions(folder, count)
variants = {"plain": {}, "table": {"table_megabytes": 64}, "table+null": {"table_megabytes": 64, "null_reduction": 2},
            "table+late": {"table_megabytes": 64, "late_reduction": 1},
            "table+both": {"table_megabytes": 64, "null_reduction": 2, "late_reduction": 1}}
base = None
for name, options in variants.items():
    started = time.perf_counter()
    rows = [debug_search(fen, depth, **options) for fen in fens]
    seconds = time.perf_counter() - started
    nodes = sum(n for _, n in rows)
    scores = [s for s, _ in rows]
    if base is None:
        base = scores
    diffs = sorted(abs(a - b) for a, b in zip(scores, base))
    same = sum(d == 0 for d in diffs); near = sum(d <= 30 for d in diffs)
    flips = sum((abs(a) >= 29000) != (abs(b) >= 29000) for a, b in zip(scores, base))
    print(f"{name:11s} depth {depth}: {nodes / len(fens) / 1e3:9.0f}k nodes/position, {seconds / len(fens) * 1000:7.0f} ms | "
          f"same {same}/{len(fens)}, within 30cp {near}/{len(fens)}, 90% diff {diffs[int(.9 * (len(diffs) - 1))]}, forced-result flips {flips}")
