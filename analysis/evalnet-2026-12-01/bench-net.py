#!/usr/bin/env python3
"""What the evaluation net costs the search: nodes per second on one middlegame position.

    cd ~/fow-sprint/repo && PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python \
        ../runs/analysis/evalnet-2026-12-01/bench-net.py [--budget 1.5] [--repeats 2] [--depth N]

One particle (the position itself), one thread, the engine's defaults otherwise, the same time
budget for every set-up; the figure is the engine's own nodes / seconds of the search.  A search
ends when the next depth would not fit the budget, so the set-ups stop at different depths;
``--depth N`` stops them all at depth N instead (with a budget that never binds).

The Mac is shared: with other work running the wall clock says little, so each line also gives
the nodes per second of processor time the search took ("cpu"), which a busy machine changes far
less; the best of the repeats is kept either way.

Each net is run twice.  "silent": random weights in every layer but the last, whose weights and
bias are 0, so the net does all its work and adds nothing -- the tree is the one the tuned
weights alone search, and the difference in speed is the arithmetic and nothing else.  "live":
the same net with random output weights, which also changes the tree (how often a quiescence
node stands pat), so its nodes per second mix the two effects.
"""
from __future__ import annotations

import argparse
import random
import resource
import statistics
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3] / "repo"
sys.path.insert(0, str(REPO))

from sprint.search import pywrap  # noqa: E402
from sprint.search.pywrap import SearchEngine  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[2] / "eval-v4" / "eval.json"
# A Queen's Gambit middlegame, White to make its tenth move: the minor pieces out, all 32 men on.
FEN = "r2q1rk1/pp1nbppp/2p1pn2/3p1b2/2PP1B2/2N1PN2/PP2BPPP/R2Q1RK1 w - - 0 10"
MAGIC = b"FOWNET1\0"


def random_net(seed: int, hidden: int, dense: int, live: bool) -> bytes:
    """A net file with weights of the size a fitted one has; ``live``: the last layer too."""
    rng = random.Random(seed)
    names = " ".join(pywrap.eval_layout()).encode() if dense else b""
    piece = [rng.randint(-60, 60) for _ in range(768 * hidden)]
    mixed = [rng.randint(-400, 400) for _ in range(dense * hidden)]
    bias = [rng.randint(-100, 355) for _ in range(hidden)]
    out = [rng.randint(-40, 40) if live else 0 for _ in range(hidden)]
    values = piece + mixed + bias + out
    return (MAGIC + struct.pack("<4i", hidden, dense, 0, len(names)) + struct.pack(f"<{len(values)}h", *values)
            + names)


def measure(weights: list[int], net: bytes | None, budget: float, depth: int, margin: int = 0) -> dict:
    with SearchEngine(True, seed=1, max_particles=1, threads=1) as engine:
        if depth > 0:
            engine.set_option("max_depth", depth)
        if margin:
            engine.set_option("net_margin", margin)
        engine.reset([FEN])
        engine.set_eval_weights(weights)
        engine.set_eval_net(net)
        before = resource.getrusage(resource.RUSAGE_SELF)
        move, stats = engine.choose(100.0, budget if depth <= 0 else 600.0)
        after = resource.getrusage(resource.RUSAGE_SELF)
    seconds = stats["ms"] / 1000.0
    busy = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
    return {"move": move, "depth": stats["depth"], "nodes": stats["nodes"], "seconds": seconds,
            "nps": stats["nodes"] / seconds, "cpu": stats["nodes"] / max(busy, 1e-9)}


def nonzero_inputs() -> int:
    """Dense inputs that are not 0 in the benchmark position (they are the ones that cost)."""
    # The counts of a position are read through the evaluation: a weight of one centipawn on one alone.
    names, count = pywrap.eval_layout(), pywrap.eval_weight_count()
    found = 1  # the phase
    for block in (0, 2):  # the mover's features, the other side's
        for index in range(len(names)):
            weights = [0] * count
            for end in range(2):
                weights[768 + (block + end) * len(names) + index] = 16
            found += pywrap.evaluate(FEN, weights) != 0
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", type=float, default=1.5, help="seconds per search")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--depth", type=int, default=0, help="search to this depth instead of to the budget")
    parser.add_argument("--net", type=Path, default=None, help="a fitted net.bin to time instead of the random ones")
    parser.add_argument("--margins", default="0", help="with --net: net_margin values to time, e.g. 0,200,400,800")
    args = parser.parse_args()
    weights = pywrap.read_eval_weights(WEIGHTS)
    dense = 2 * len(pywrap.eval_layout()) + 1
    setups: list[tuple[str, bytes | None]] = [("(a) tuned weights only", None)]
    for label, hidden, inputs in (("(b) + net H=256 D=0", 256, 0), (f"(c) + net H=256 D={dense}", 256, dense),
                                  ("(d) + net H=512 D=0", 512, 0)):
        setups.append((f"{label}, silent", random_net(hidden + inputs, hidden, inputs, live=False)))
        setups.append((f"{label}, live", random_net(hidden + inputs, hidden, inputs, live=True)))
    margin_of = {label: 0 for label, _ in setups}
    if args.net is not None:
        fitted = pywrap.read_eval_net(args.net)
        setups = setups[:1] + [(f"{args.net.parent.name} margin {margin}", fitted) for margin in args.margins.split(",")]
        margin_of = {label: (int(label.rsplit(" ", 1)[1]) if net is not None else 0) for label, net in setups}
    print(f"library {pywrap.library_version()} ({', '.join(pywrap.loaded_libraries())}); {FEN}")
    limit = f"depth {args.depth}" if args.depth > 0 else f"budget {args.budget:g} s"
    print(f"{limit}, best of {args.repeats}; {nonzero_inputs()} of {dense} dense inputs are not 0 here")
    base = base_cpu = None
    for label, net in setups:
        runs = [measure(weights, net, args.budget, args.depth, margin_of[label]) for _ in range(args.repeats)]
        best = max(runs, key=lambda run: run["nps"])
        cpu = max(run["cpu"] for run in runs)
        base, base_cpu = base or best["nps"], base_cpu or cpu
        spread = statistics.pstdev(run["nps"] for run in runs) / best["nps"]
        print(f"{label:34s} {best['nps'] / 1000:6.0f} knps {100 * best['nps'] / base:5.1f}%  "
              f"cpu {cpu / 1000:6.0f} knps {100 * cpu / base_cpu:5.1f}%  "
              f"depth {best['depth']:2d}  {best['nodes']:8d} nodes in {best['seconds']:.2f} s  "
              f"{best['move']}  (spread {100 * spread:.1f}%)")


if __name__ == "__main__":
    main()
