"""Differential-testing harness: the course referee (oracle) versus ``fow_cli``.

``starter/referee.py`` is the single source of truth for the rules.  This module
turns a move list into the per-ply facts the referee would produce (board,
observations, pseudo-legal moves, outcome, repetition key) and parses the same
facts out of ``fow_cli replay`` so tests can compare them field by field.

Nothing here re-implements a rule: every value on the reference side comes from
a ``referee`` function called exactly the way ``referee.run_match`` calls it.
"""
from __future__ import annotations

import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
REPO_DIR = ENGINE_DIR.parents[1]
STARTER_DIR = REPO_DIR / "starter"
BUILD_SCRIPT = ENGINE_DIR / "build.sh"
CLI_PATH = ENGINE_DIR / "build" / "fow_cli"

DEFAULT_MAX_PLIES = 10000  # referee.run_match default
MOVE_LIMIT = ("1/2-1/2", "Move limit reached")
RULE_REASONS = frozenset(
    {"King capturable", "Threefold repetition", "50-move rule", "No legal moves", MOVE_LIMIT[1]}
)
NO_RESULT, NO_REASON = "*", "-"
BUILD_TIMEOUT_SECONDS = 300
CLI_TIMEOUT_SECONDS = 600


def _import_referee():
    """Import the untouched starter referee without leaving bytecode in starter/."""
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(STARTER_DIR))
    try:
        import chess as chess_module
        import referee as referee_module
    finally:
        sys.path.remove(str(STARTER_DIR))
        sys.dont_write_bytecode = previous
    return chess_module, referee_module


chess, referee = _import_referee()

_CASTLING_FLAGS = ((chess.BB_H1, "K"), (chess.BB_A1, "Q"), (chess.BB_H8, "k"), (chess.BB_A8, "q"))


@dataclass(frozen=True)
class Frame:
    """Everything compared at one ply.  ``key_hash`` exists on the engine side only."""

    ply: int
    board: str
    turn: str
    white: str
    black: str
    result: str | None
    reason: str | None
    repetitions: int
    key: str
    halfmove: int
    moves: tuple[str, ...]
    key_hash: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class EngineGame:
    frames: tuple[Frame, ...]
    status: str


def build_engine() -> Path:
    """Run build.sh and return the CLI path; raises with the compiler output on failure."""
    if not BUILD_SCRIPT.is_file():
        raise FileNotFoundError(f"engine build script is missing: {BUILD_SCRIPT}")
    done = subprocess.run(
        ["bash", str(BUILD_SCRIPT)], capture_output=True, text=True, timeout=BUILD_TIMEOUT_SECONDS, check=False
    )
    if done.returncode != 0 or not CLI_PATH.is_file():
        raise RuntimeError(f"engine build failed ({done.returncode}):\n{done.stdout}\n{done.stderr}")
    return CLI_PATH


def run_cli(args: Sequence[str], stdin: str = "") -> str:
    done = subprocess.run(
        [str(CLI_PATH), *args], input=stdin, capture_output=True, text=True, timeout=CLI_TIMEOUT_SECONDS, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"fow_cli {' '.join(args)} exited {done.returncode}: {done.stderr[-2000:]}")
    return done.stdout


# --------------------------------------------------------------------------- reference side


def expand_board_fen(board_fen: str) -> str:
    """'8/8/...' piece placement -> the 64-character a1..h8 string used in replays."""
    ranks = []
    for rank in board_fen.split("/"):
        ranks.append("".join("-" * int(ch) if ch.isdigit() else ch for ch in rank))
    if len(ranks) != 8 or any(len(rank) != 8 for rank in ranks):
        raise ValueError(f"malformed board fen: {board_fen!r}")
    return "".join(reversed(ranks))


def key_string(key: tuple) -> str:
    """Injective rendering of ``referee.position_key`` in the engine's exact-key syntax."""
    board_fen, turn, rights, ep_square = key
    flags = "".join(flag for mask, flag in _CASTLING_FLAGS if rights & mask)
    leftover = rights & ~sum(mask for mask, _ in _CASTLING_FLAGS)
    if leftover:
        flags += f"+{leftover:x}"
    ep_name = "-" if ep_square is None else chess.SQUARE_NAMES[ep_square]
    return f"{expand_board_fen(board_fen)}/{'w' if turn else 'b'}/{flags or '-'}/{ep_name}"


class ReferenceGame:
    """A board plus the repetition Counter, advanced exactly like ``referee.run_match``."""

    def __init__(self, fen: str | None = None, max_plies: int = DEFAULT_MAX_PLIES):
        self.board = referee.FowBoard(fen) if fen else referee.FowBoard()
        self.max_plies = max_plies
        self.repetitions = Counter({referee.position_key(self.board): 1})

    def legal_moves(self) -> list:
        return referee.fow_moves(self.board)

    def outcome(self) -> tuple[str, str] | None:
        terminal = referee.outcome(self.board, self.repetitions)
        if terminal is None and len(self.board.move_stack) >= self.max_plies:
            return MOVE_LIMIT
        return terminal

    def push(self, move) -> None:
        if move not in referee.fow_moves(self.board):
            raise ValueError(f"illegal reference move {move.uci()} in {self.board.fen(en_passant='fen')}")
        self.board.push(move)
        self.repetitions[referee.position_key(self.board)] += 1

    def frame(self) -> Frame:
        board = self.board
        made = referee.make_frame(board, (0.0, 0.0))
        terminal = self.outcome()
        key = referee.position_key(board)
        return Frame(
            ply=made["ply"],
            board=made["board"],
            turn="w" if board.turn else "b",
            white=made["white"],
            black=made["black"],
            result=terminal[0] if terminal else None,
            reason=terminal[1] if terminal else None,
            repetitions=self.repetitions[key],
            key=key_string(key),
            halfmove=board.halfmove_clock,
            moves=tuple(sorted(move.uci() for move in referee.fow_moves(board))),
        )


def reference_trace(
    moves: Iterable[str], fen: str | None = None, max_plies: int = DEFAULT_MAX_PLIES
) -> tuple[Frame, ...]:
    """Frames for ply 0..len(moves); keeps going through terminal positions."""
    game = ReferenceGame(fen, max_plies)
    frames = [game.frame()]
    for uci in moves:
        game.push(chess.Move.from_uci(uci))
        frames.append(game.frame())
    return tuple(frames)


# --------------------------------------------------------------------------- engine side


def replay_line(moves: Iterable[str], fen: str | None = None, max_plies: int | None = None) -> str:
    """One ``fow_cli replay`` input line: [maxplies N] [fen <6 fields>] move*."""
    parts: list[str] = []
    if max_plies is not None:
        parts += ["maxplies", str(max_plies)]
    if fen is not None:
        fen_fields = fen.split()
        if len(fen_fields) != 6:
            raise ValueError(f"replay lines need a 6-field FEN, got {fen!r}")
        parts += ["fen", *fen_fields]
    parts += list(moves)
    return " ".join(parts)


def _parse_frame(columns: list[str]) -> Frame:
    (_, ply, board, turn, white, black, result, reason, repetitions, key, key_hash, halfmove, moves) = columns
    return Frame(
        ply=int(ply),
        board=board,
        turn=turn,
        white=white,
        black=black,
        result=None if result == NO_RESULT else result,
        reason=None if reason == NO_REASON else reason,
        repetitions=int(repetitions),
        key=key,
        halfmove=int(halfmove),
        moves=tuple(moves.split()),
        key_hash=key_hash,
    )


def parse_replay_output(text: str) -> list[EngineGame]:
    games: list[EngineGame] = []
    frames: list[Frame] | None = None
    for line in text.splitlines():
        columns = line.split("\t")
        kind = columns[0]
        if kind == "game":
            if frames is not None:
                raise ValueError("fow_cli replay: 'game' before previous 'end'")
            frames = []
        elif kind == "ply" and frames is not None:
            frames.append(_parse_frame(columns))
        elif kind == "end" and frames is not None:
            games.append(EngineGame(tuple(frames), columns[2]))
            frames = None
        else:
            raise ValueError(f"fow_cli replay: unexpected line {line!r}")
    if frames is not None:
        raise ValueError("fow_cli replay: output ended inside a game")
    return games


def engine_replay(lines: Sequence[str]) -> list[EngineGame]:
    """Run ``fow_cli replay`` over the given input lines (one game per line)."""
    games = parse_replay_output(run_cli(["replay"], "".join(line + "\n" for line in lines)))
    if len(games) != len(lines):
        raise ValueError(f"fow_cli replay returned {len(games)} games for {len(lines)} lines")
    return games


# --------------------------------------------------------------------------- comparison


def first_difference(expected: Sequence[Frame], engine: EngineGame) -> str | None:
    """Human-readable description of the first field that differs, or None."""
    if engine.status != "ok":
        return f"engine status {engine.status!r}"
    for want, got in zip(expected, engine.frames):
        for item in fields(Frame):
            if not item.compare:
                continue
            a, b = getattr(want, item.name), getattr(got, item.name)
            if a != b:
                detail = f"\n  referee: {a!r}\n  engine:  {b!r}"
                if item.name == "moves":
                    detail += f"\n  referee only: {sorted(set(a) - set(b))}\n  engine only:  {sorted(set(b) - set(a))}"
                return f"ply {want.ply}: {item.name} differs{detail}\n  board: {want.board} turn {want.turn}"
    if len(expected) != len(engine.frames):
        return f"frame count differs: referee {len(expected)}, engine {len(engine.frames)}"
    return None
