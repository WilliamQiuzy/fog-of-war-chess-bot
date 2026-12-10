#!/usr/bin/env python3
"""The truth head on the decisions of e1y.py: what the network says of every move, from what we were shown.

    PYTHONPATH=~/fow-sprint/repo python e1z.py E1Y_DIR CHECKPOINT OUT_DIR [WORKERS=88]

For every decision e1y.py kept (our v10 ladder games from 2026-11-21 on; the same date guard), the game is
replayed through the bot's own encoder and the checkpoint's truth head is read for every legal move -- no
search, no belief.  e1y.py has the engine adviser's values and the judge's verdict (Stockfish depth 10 on
the true board) for the search's candidates; the network's two best moves of all are judged here the same way
where e1y.py did not, so that the reader (e1z_read.py) can also try the network as the one that proposes.
One line per decision in OUT_DIR/GAME.jsonl: {id, ply, net: {uci: value}, extra: {uci: [value after, king lost]}}.
A rerun skips finished games.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1x import FITTED_UNTIL, JUDGE_DEPTH, ROOT, SF, Fish, king_lost, wp  # noqa: E402

EXTRA = 2   # the network's best moves of all that are judged here if e1y.py did not judge them


def judge(fish: Fish, truth: chess.Board, uci: str, white: bool) -> list:
    """[the mover's win probability after the move on the true board, whether it loses the king] as e1y.py has it."""
    move = chess.Move.from_uci(uci)
    if king_lost(truth, move):
        return [0.0, True]
    board = truth.copy(stack=False)
    board.push(move)
    if board.king(not white) is None:
        return [1.0, False]
    cp = fish.single(board, JUDGE_DEPTH)
    return [None if cp is None else round(1.0 - wp(cp), 4), False]


def one(job) -> tuple[str, int, float]:
    path, rows_path, checkpoint, out_dir = job
    import torch
    from sprint.bot.encoder import LiveEncoder
    from sprint.bot.model_io import load_net, predict
    from sprint.data import features as F
    from sprint.starter_rules import FowBoard
    started = time.time()
    torch.set_num_threads(1)
    game = json.loads(Path(path).read_text())
    if game["createdAt"][:10] <= FITTED_UNTIL:
        raise SystemExit(f"{path}: played {game['createdAt'][:10]}, inside the models' training days")
    wanted = {row["ply"]: row for row in map(json.loads, Path(rows_path).read_text().splitlines())}
    model = load_net(Path(checkpoint))
    if not getattr(model, "has_truth", False):
        raise SystemExit(f"{checkpoint} has no truth head")
    white = game["white"] == "Preface"
    side, name, frames = (chess.WHITE if white else chess.BLACK), ("white" if white else "black"), game["frames"]
    encoder = LiveEncoder(side)
    fish = Fish()
    truth = FowBoard()
    out = []
    for t, frame in enumerate(frames):
        if t:
            truth.push(chess.Move.from_uci(frame["move"]))
        if truth.king(True) is None or truth.king(False) is None or t + 1 >= len(frames):
            break
        encoder.observe(frame[name])
        if (t % 2 == 0) != white:
            continue
        if t in wanted:
            values = predict(model, encoder.inputs(frame["clocks"][0 if white else 1]))["truth"]
            net = {move.uci(): round(float(values[F.policy_index(move.from_square, move.to_square, side)]), 4)
                   for move in encoder.legal_moves() if move.promotion in (None, chess.QUEEN)}
            judged = wanted[t]["judged"]
            extra = {uci: judge(fish, truth, uci, white) for uci in sorted(net, key=net.get, reverse=True)[:EXTRA] if uci not in judged}
            out.append({"id": Path(path).stem, "ply": t, "net": net, "extra": extra})
        encoder.record_move(chess.Move.from_uci(frames[t + 1]["move"]))
    fish.quit()
    target = Path(out_dir) / f"{Path(path).stem}.jsonl"
    part = target.with_suffix(".part")
    part.write_text("".join(json.dumps(row) + "\n" for row in out))
    part.rename(target)
    return Path(path).stem, len(out), time.time() - started


def main() -> None:
    source, checkpoint, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 88
    if SF is None:
        raise SystemExit("no stockfish on this machine")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(ROOT / "data/ladder/games" / f"{rows.stem}.json"), str(rows), str(checkpoint), str(out_dir))
            for rows in sorted(source.glob("*.jsonl")) if not (out_dir / rows.name).exists()]
    print(f"{len(jobs)} games to do; {checkpoint}", flush=True)
    started, decisions = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            name, rows, _ = future.result()
            decisions += rows
            if count % 50 == 0 or count == len(jobs):
                print(f"{count}/{len(jobs)} games, {decisions} decisions, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
