"""Plays one game in this process and records what the bot knew at every move it made.

    python tools/demo_record.py --out runs/demo/game.json [--opponent self|policy] [--seed 7]
                                [--engine /path/to/stockfish] [--base 180 --increment 2]

White is the ladder bot (version 16: the options of tools/package_v16.sh, the files of models/v16).  Black is
the same bot with another seed (``self``) or the observation network playing without search (``policy``).
After every decision of a ladder bot the record takes, besides the true board and both views:

- the belief: for every square, how likely each enemy piece stands there (from the weighted particles);
- the weight the belief gives the true position, and how well it places the enemy men it cannot see;
- what the search reported (depth, value, nodes) and its best candidates.

The bot is read only after it has answered, and never told the truth.  tools/demo_render.py turns the record
into pictures.  Needs: starter/ (python tools/fetch_deps.py starter), the search library, requirements.txt.
"""
from __future__ import annotations

import argparse
import io
import json
import shlex
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGE_SCRIPT = ROOT / "tools" / "package_v16.sh"
MODELS = ROOT / "models" / "v16"
SQUARES = 64
MIN_SHARE = 0.005  # belief entries below this are left out of the record
TOP_MOVES = 4
LADDER_BOT, POLICY_BOT = "ladder bot v16", "policy network, no search"


def ladder_arguments(script: Path = PACKAGE_SCRIPT) -> dict[str, Any]:
    """The playing options the package script gives the bot: {"options", "guide", "variety", "repertoire"}."""
    text = "\n".join(line for line in script.read_text().splitlines() if not line.lstrip().startswith("#"))
    words = shlex.split(text.replace("\\\n", " "))
    found: dict[str, Any] = {"options": {}, "guide": {}, "variety": 0, "repertoire": None}
    for flag, value in zip(words, words[1:]):
        if flag in ("--option", "--guide"):
            name, separator, number = value.partition("=")
            if not separator:
                raise ValueError(f"{script.name}: {flag} {value!r} is not NAME=VALUE")
            found["options" if flag == "--option" else "guide"][name] = float(number)
        elif flag == "--variety":
            found["variety"] = int(value)
        elif flag == "--repertoire":
            found["repertoire"] = value
    if not found["options"]:
        raise ValueError(f"{script.name}: no --option found")
    return found


def marginals(particles: Sequence[tuple[str, float]], enemy: chess.Color) -> list[dict[str, float]]:
    """For each square a1..h8: the share of the belief's weight in which each enemy piece stands on it."""
    if not particles:
        return [{} for _ in range(SQUARES)]
    boards = np.frombuffer("".join(key[:SQUARES] for key, _ in particles).encode("ascii"), dtype=np.uint8)
    boards = boards.reshape(len(particles), SQUARES)
    weights = np.asarray([weight for _, weight in particles], dtype=np.float64)
    total = float(weights.sum())
    if total <= 0:
        return [{} for _ in range(SQUARES)]
    result: list[dict[str, float]] = [{} for _ in range(SQUARES)]
    for symbol in ("pnbrqk" if enemy == chess.BLACK else "PNBRQK"):
        share = (boards == ord(symbol)).T @ weights / total
        for square in np.flatnonzero(share >= MIN_SHARE):
            result[int(square)][symbol] = round(float(share[square]), 4)
    return result


def hidden_enemies(board: str, view: str, enemy: chess.Color) -> list[int]:
    """Squares of the enemy men the view does not show."""
    return [square for square in range(SQUARES)
            if view[square] == "?" and board[square].isalpha() and board[square].islower() == (enemy == chess.BLACK)]


def located(belief: Sequence[dict[str, float]], board: str, view: str, enemy: chess.Color) -> float | None:
    """Mean belief that each unseen enemy man is where it is; None when the view shows them all."""
    squares = hidden_enemies(board, view, enemy)
    if not squares:
        return None
    return round(sum(belief[square].get(board[square], 0.0) for square in squares) / len(squares), 4)


def board_string(board: chess.Board) -> str:
    return "".join(board.piece_at(square).symbol() if board.piece_at(square) else "-" for square in range(SQUARES))


def mind_of(player: Any, board: chess.Board, view: str, side: chess.Color, log: io.StringIO) -> dict[str, Any] | None:
    """What a ladder bot held when it answered: read after the fact, from its belief and its own log line."""
    engine = getattr(player, "engine", None)
    if engine is None:
        return None
    particles = engine.particles()
    belief = marginals(particles, not side)
    truth = board_string(board)
    mind: dict[str, Any] = {
        "belief": [[square, entry] for square, entry in enumerate(belief) if entry],
        "particles": len(particles),
        "truth": round(engine.weight_of(board.fen(en_passant="fen")), 6),  # as the particles' keys: any en-passant square
        "located": located(belief, truth, view, not side),
        "hidden": len(hidden_enemies(truth, view, not side)),
    }
    lines = [line for line in log.getvalue().splitlines() if line.startswith("{")]
    if lines:
        report = json.loads(lines[-1])
        mind["report"] = {key: report[key] for key in ("depth", "value", "nodes", "ms", "belief_ms", "p_loss", "eng",
                                                        "setup", "prep", "deferred", "budget") if key in report}
    try:
        top = sorted(engine.last_decision().get("top", []), key=lambda entry: entry.get("q", entry["v"]), reverse=True)
        mind["top"] = [{"move": entry["m"], "value": round(entry["v"], 3)} for entry in top[:TOP_MOVES]]
    except Exception:  # noqa: BLE001 - a turn answered from a table has no search to report
        mind["top"] = []
    return mind


def play(players: dict[chess.Color, Any], logs: dict[chess.Color, io.StringIO | None], base: float, increment: float,
         max_plies: int, progress: Callable[[str], None] = lambda text: None) -> dict[str, Any]:
    """The referee's loop: both sides see the position, the mover answers on its clock, the move is made.

    Should a player or the reading of its belief raise, the game stops there with the result "*" and the record
    keeps what was played: a long game is not thrown away for it."""
    from sprint.starter_rules import FowBoard, fow_moves, observation, outcome, position_key

    board = FowBoard()
    clocks = {chess.WHITE: float(base), chess.BLACK: float(base)}
    repetitions = Counter({position_key(board): 1})
    frames: list[dict[str, Any]] = []
    while True:
        ended = outcome(board, repetitions)  # before the ply limit, as the referee has it
        if ended:
            result, reason = ended
            break
        if len(board.move_stack) >= max_plies:
            result, reason = "1/2-1/2", "Move limit reached"
            break
        views = {side: observation(board, side) for side in (chess.WHITE, chess.BLACK)}
        side = board.turn
        try:
            for seat, player in players.items():
                player.observe(views[seat])
            started = time.perf_counter()
            move = players[side].choose(clocks[side])
            clocks[side] -= time.perf_counter() - started
        except Exception as error:  # noqa: BLE001 - the record so far is kept
            result, reason = "*", f"Recording stopped: {'White' if side else 'Black'} raised {error!r}"
            break
        if clocks[side] < 0:
            result, reason = ("0-1" if side else "1-0"), "Time forfeit"
            break
        if move not in fow_moves(board):
            result, reason = ("0-1" if side else "1-0"), f"Illegal move: {move.uci()}"
            break
        frame: dict[str, Any] = {
            "ply": len(board.move_stack), "board": board_string(board), "white": views[chess.WHITE],
            "black": views[chess.BLACK], "move": move.uci(),
            "clocks": [round(clocks[chess.WHITE], 2), round(clocks[chess.BLACK], 2)],
        }
        log = logs[side]
        try:
            if log is not None:
                frame["mind"] = mind_of(players[side], board, views[side], side, log)
            players[side].record(move)
        except Exception as error:  # noqa: BLE001 - the record so far is kept
            result, reason = "*", f"Recording stopped: {'White' if side else 'Black'} raised {error!r}"
            break
        frames.append(frame)
        board.push(move)
        clocks[side] += increment
        repetitions[position_key(board)] += 1
        progress(f"{frame['ply'] + 1:3d} {'w' if side else 'b'} {frame['move']:5s} clock {clocks[side]:6.1f}")
    frames.append({"ply": len(board.move_stack), "board": board_string(board),
                   "white": observation(board, chess.WHITE), "black": observation(board, chess.BLACK), "move": None,
                   "clocks": [round(clocks[chess.WHITE], 2), round(clocks[chess.BLACK], 2)]})
    return {"result": result, "reason": reason, "frames": frames,
            "timeControl": {"baseSeconds": base, "incrementSeconds": increment}}


def ladder_bot(side: chess.Color, seed: int, engine: str | None, log: io.StringIO, models: Path = MODELS) -> Any:
    """Version 16 as the package starts it, with the prepared table of the package beside it."""
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.bot.search_bot import load_prepared
    from sprint.search.pywrap import read_eval_weights, read_opponent_net

    torch.set_num_threads(1)
    arguments = ladder_arguments()
    player = HybridPlayer(
        side, load_net(models / "model.pt"), seed=seed, options=arguments["options"], guidance=arguments["guide"],
        variety=arguments["variety"], repertoire=arguments["repertoire"], log=log,
        eval_weights=read_eval_weights(models / "eval.json"), opponent_net=read_opponent_net(models / "opp.bin"),
        engine_path=engine,
    )
    player.prepared = load_prepared(models / "prepared.json")
    return player


def policy_bot(side: chess.Color, seed: int, models: Path = MODELS) -> Any:
    from sprint.bot.model_io import load_net
    from sprint.bot.net_bot import NetPlayer

    return NetPlayer(side, load_net(models / "model.pt"), temperature=0.5, seed=seed, sample_moves=6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="the record (JSON)")
    parser.add_argument("--opponent", choices=("self", "policy"), default="self", help="who plays Black")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--engine", default=None, metavar="PATH", help="a Stockfish binary for the bot's adviser")
    parser.add_argument("--base", type=float, default=180.0)
    parser.add_argument("--increment", type=float, default=2.0)
    parser.add_argument("--max-plies", type=int, default=300)
    args = parser.parse_args(argv)
    logs: dict[chess.Color, io.StringIO | None] = {chess.WHITE: io.StringIO(), chess.BLACK: None}
    players: dict[chess.Color, Any] = {chess.WHITE: ladder_bot(chess.WHITE, args.seed, args.engine, logs[chess.WHITE])}
    if args.opponent == "self":
        logs[chess.BLACK] = io.StringIO()
        players[chess.BLACK] = ladder_bot(chess.BLACK, args.seed + 1, args.engine, logs[chess.BLACK])
    else:
        players[chess.BLACK] = policy_bot(chess.BLACK, args.seed + 1)
    try:
        record = play(players, logs, args.base, args.increment, args.max_plies,
                      progress=lambda text: print(text, file=sys.stderr, flush=True))
    finally:
        for player in players.values():
            close = getattr(player, "close", None)
            if close is not None:
                close()
    record.update(white=LADDER_BOT, black=LADDER_BOT if args.opponent == "self" else POLICY_BOT, seed=args.seed,
                  adviser=bool(args.engine))
    problems = [line for log in logs.values() if log is not None for line in log.getvalue().splitlines()
                if "problem" in line]
    record["problems"] = problems
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, separators=(",", ":")) + "\n")
    print(f"{record['result']} ({record['reason']}) in {len(record['frames']) - 1} plies; "
          f"{len(problems)} problem lines -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
