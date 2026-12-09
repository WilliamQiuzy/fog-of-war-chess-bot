"""A chess engine's second opinion on the search's move, taken on the heaviest particles of the belief.

    adviser = EngineAdviser("/opt/homebrew/bin/stockfish")
    answer = adviser.advise(engine.particles(), ["e2e4", "g1f3"], seconds=0.5)
    answer["values"]    # {"e2e4": 0.52, "g1f3": 0.55}: win probability for the side to move, over the belief
    adviser.close()

Each of the heaviest particles is a position the opponent may have made; the engine rates the candidate
moves there (one multi-line call), and a move's value is the average of its win probabilities weighted
by the particles' weights.  This variant has no check rule, so a candidate may be legal for the referee and
no chess move: it is worth nothing if it leaves the mover's king attacked or missing, everything if it takes
the enemy king, and else as little as the worst move the engine did rate there.

Nothing here raises: an engine that cannot be started, dies and cannot be restarted, fails more than
MAX_RESTARTS times or once does not answer in time (``hung``: it is killed) is a dead adviser (``alive`` is
False) whose ``advise`` answers None.  Problems go to ``log``, one line each.
"""
from __future__ import annotations

import asyncio
import heapq
import math
import os
import signal
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import TextIO

import chess
import chess.engine

CENTIPAWN_SLOPE = 0.00368208  # logistic slope of a win probability per centipawn
CENTIPAWN_LIMIT = 1500.0  # scores are clamped to this before they are turned into probabilities
MATE_SCORE = 10000  # centipawns that stand for a mate
MIN_CALL_SECONDS = 0.02  # one engine call never gets less than this, however little of the time is left
ENGINE_TIMEOUT_SECONDS = 5.0  # python-chess: what the engine's start-up may take (before the game clock runs)
CALL_TIMEOUT_SECONDS = 1.0  # by how much a call may overrun its own limit before the engine counts as hung
MAX_RESTARTS = 2  # in a game, for an engine that dies; one that hangs is killed and not started again
SETTLE_SECONDS = 0.2  # after a kill, before the library's thread for the engine is told that it is over
# What Stockfish copes with: any other flaw in a position (a missing or second king, a pawn on a back rank,
# nine pawns, a side not to move that is in check) makes it exit, which costs a restart for nothing.
ENGINE_TOLERATES = (chess.STATUS_BAD_CASTLING_RIGHTS | chess.STATUS_INVALID_EP_SQUARE | chess.STATUS_IMPOSSIBLE_CHECK
                    | chess.STATUS_TOO_MANY_CHECKERS)


def win_probability(centipawns: float) -> float:
    """The chance of winning that a score stands for: logistic in centipawns, clamped to +-CENTIPAWN_LIMIT."""
    capped = max(-CENTIPAWN_LIMIT, min(CENTIPAWN_LIMIT, centipawns))
    return 1.0 / (1.0 + math.exp(-CENTIPAWN_SLOPE * capped))


def particle_board(key: str) -> chess.Board:
    """The position of a particle key (``<64 board characters>/<w|b>/<castling or ->/<en passant or ->``).

    Raises ValueError for a key that names none.
    """
    fields = key.split("/")
    if len(fields) != 4 or len(fields[0]) != 64 or fields[1] not in ("w", "b"):
        raise ValueError(f"not a particle key: {key!r}")
    squares, turn, castling, passant = fields
    board = chess.Board(None)
    for square, symbol in enumerate(squares):
        if symbol.isalpha():
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.turn = turn == "w"
    board.set_castling_fen(castling)
    board.ep_square = None if passant == "-" else chess.parse_square(passant)
    return board


def engine_board(key: str) -> chess.Board | None:
    """The particle's position, or None where there is nothing for an engine to rate: no position, or one it dies on."""
    try:
        board = particle_board(key)
    except (ValueError, AttributeError):  # not a key, or not even text
        return None
    return None if board.status() & ~ENGINE_TOLERATES else board


def king_lost(board: chess.Board, move: chess.Move) -> bool:
    """After ``move`` (by the referee's rules) the mover's king can be taken, or is gone."""
    after = board.copy(stack=False)
    mover = after.turn
    after.push(move)
    king = after.king(mover)
    return king is None or after.is_attacked_by(not mover, king)


def takes_king(board: chess.Board, move: chess.Move) -> bool:
    """``move`` captures the enemy king."""
    target = board.piece_at(move.to_square)
    return target is not None and target.piece_type == chess.KING and target.color != board.turn


def unscored_value(board: chess.Board, move: chess.Move, worst: float | None) -> float | None:
    """The value of a candidate the engine did not rate (no chess move here): 0.0 if the mover's king is lost
    by it, 1.0 if it takes the enemy king, else ``worst`` (the least the engine gave a move here; None: nothing)."""
    if not board.is_pseudo_legal(move):  # this particle has no such move at all
        return worst
    if takes_king(board, move):
        return 1.0
    return 0.0 if king_lost(board, move) else worst


def candidate_values(board: chess.Board, moves: Sequence[chess.Move],
                     rated: Mapping[str, float]) -> dict[str, float] | None:
    """{uci: value} of every candidate in this position, from the engine's ``rated`` win probabilities and
    ``unscored_value``; None when a candidate has neither."""
    worst = min(rated.values(), default=None)
    values: dict[str, float] = {}
    for move in moves:
        value = rated.get(move.uci())
        if value is None:
            value = unscored_value(board, move, worst)
        if value is None:
            return None
        values[move.uci()] = value
    return values


def weighted_values(rows: Iterable[tuple[float, Mapping[str, float]]], aversion: float = 0.0) -> dict[str, float]:
    """{move: its values averaged by weight} over (weight, {move: value}) rows; no weight, no opinion.

    With ``aversion`` above 0 the average is risk-averse, as the search's own is: of exp(-aversion * utility)
    with utility 2 * value - 1, given back as the sure value of the same utility.  A move that fails badly
    in some particles then stands below one that is as good on average everywhere.
    """
    mass: dict[str, float] = {}
    total: dict[str, float] = {}
    for weight, values in rows:
        for move, value in values.items():
            mass[move] = mass.get(move, 0.0) + weight
            total[move] = total.get(move, 0.0) + weight * (math.exp(-aversion * (2.0 * value - 1.0)) if aversion > 0.0
                                                           else value)
    means = {move: total[move] / mass[move] for move in total if mass[move] > 0.0}
    if aversion > 0.0:
        return {move: 0.5 * (1.0 - math.log(mean) / aversion) for move, mean in means.items()}
    return means


def candidate_moves(candidates: Iterable[str]) -> tuple[list[chess.Move], list[str]]:
    """The distinct moves among UCI strings, in order, and the strings that are none."""
    moves: list[chess.Move] = []
    bad: list[str] = []
    for text in candidates:
        try:
            move = chess.Move.from_uci(text)
        except (ValueError, AttributeError):
            bad.append(str(text))
            continue
        if move not in moves:
            moves.append(move)
    return moves, bad


def _settle(engine: chess.engine.SimpleEngine) -> None:
    """Let the library's thread for a killed engine end.

    It waits for the engine's return code, which the library (chess 1.11.2) fails to set when the call it had
    given up on is told of the engine's end; Python would wait for that thread at exit.  Set shortly after the
    kill, so the library's own handling of the engine's end has had its turn.
    """
    loop, ended = engine.protocol.loop, engine.protocol.returncode
    loop.call_soon_threadsafe(loop.call_later, SETTLE_SECONDS, lambda: ended.done() or ended.set_result(-signal.SIGKILL))


class EngineAdviser:
    """One UCI engine process, asked particle by particle how it rates a few moves."""

    def __init__(self, path: str, threads: int = 1, hash_mb: int = 32, log: TextIO | None = None) -> None:
        self.path = os.path.expanduser(str(path))
        self.threads, self.hash_mb, self.log = threads, hash_mb, log
        self.engine: chess.engine.SimpleEngine | None = None
        self.alive = False  # False once the engine cannot be had
        self.hung = False  # it stopped answering and was killed: the library's thread for it never ends
        self.restarts = 0
        self._start()

    # ------------------------------------------------------------------ the engine process

    def _start(self) -> bool:
        """(Re)start the engine process; False, with the adviser dead, when that cannot be done."""
        self._stop()
        try:
            self.engine = chess.engine.SimpleEngine.popen_uci(self.path, timeout=ENGINE_TIMEOUT_SECONDS)
            wanted = {"Threads": self.threads, "Hash": self.hash_mb}
            self.engine.configure({name: value for name, value in wanted.items() if name in self.engine.options})
            self.engine.timeout = CALL_TIMEOUT_SECONDS  # from here on the clock is the game's
        except Exception as error:  # noqa: BLE001 - no engine, no advice
            self._stop()
            self.alive = False
            self._problem(f"cannot start {self.path}: {error!r}")
            return False
        self.alive = True
        return True

    def _stop(self) -> None:
        engine, self.engine = self.engine, None
        for end in (engine.quit, engine.close) if engine is not None else ():
            try:
                end()
            except Exception:  # noqa: BLE001 - it may be gone already
                pass

    def _kill(self) -> None:
        """End an engine that does not answer, by signal: asking it to quit would be waited for as well."""
        engine, self.engine = self.engine, None
        self.alive, self.hung = False, True
        if engine is None:
            return
        for end in (lambda: os.kill(engine.protocol.transport.get_pid(), signal.SIGKILL), engine.close,
                    lambda: _settle(engine)):
            try:
                end()
            except Exception:  # noqa: BLE001 - it may be gone already
                pass

    def close(self) -> None:
        """Quit the engine process.  Safe to call twice; the adviser is dead afterwards."""
        self.alive = False
        self._stop()

    def _problem(self, text: str) -> None:
        if self.log is None:
            return
        try:
            self.log.write(f"[engine_adviser] problem: {text}\n")
            self.log.flush()
        except Exception:  # noqa: BLE001 - a log that fails must not cost the move
            pass

    # ------------------------------------------------------------------ advice

    def advise(self, particles: Iterable[tuple[str, float]], candidates: Sequence[str], seconds: float,
               max_particles: int = 16, nodes: int = 20000, aversion: float = 0.0) -> dict | None:
        """How the engine rates ``candidates`` (UCI moves of the side to move) on the heaviest ``max_particles``.

        The particles are taken heaviest first until ``seconds`` have passed (the one in hand is always
        finished, and the first is always taken); each engine call is cut off at ``nodes`` nodes or what
        is left of the time, at least MIN_CALL_SECONDS.  Returns {"values": {uci: weighted win probability
        for the side to move (risk-averse with ``aversion`` above 0: see ``weighted_values``)}, "used":
        particles used, "coverage": their share of the whole belief's weight, "ms": time taken}, or None
        when no particle could be used or the adviser is dead.
        """
        if not self.alive:
            return None
        started = time.monotonic()
        try:
            return self._advise(particles, candidates, seconds, max_particles, nodes, started, aversion)
        except Exception as error:  # noqa: BLE001 - advice is optional, whatever goes wrong
            self._problem(f"advise: {error!r}")
            return None

    def _advise(self, particles: Iterable[tuple[str, float]], candidates: Sequence[str], seconds: float,
                max_particles: int, nodes: int, started: float, aversion: float) -> dict | None:
        moves, bad = candidate_moves(candidates)
        if bad:
            self._problem(f"not moves: {bad}")
        belief = [(key, weight) for key, weight in particles if math.isfinite(weight) and weight > 0.0]
        if not moves or not belief:
            return None
        rows: list[tuple[float, dict[str, float]]] = []
        tried = 0
        for key, weight in heapq.nlargest(max_particles, belief, key=lambda particle: particle[1]):
            left = seconds - (time.monotonic() - started)
            if tried and left <= 0.0:
                break
            board = engine_board(key)
            if board is None:
                continue
            tried += 1
            values = self._values(board, moves, nodes, max(left, MIN_CALL_SECONDS))
            if values is not None:
                rows.append((weight, values))
            if not self.alive:
                break
        if not rows:
            return None
        used = math.fsum(weight for weight, _ in rows)
        coverage = used / math.fsum(weight for _, weight in belief)
        return {"values": weighted_values(rows, aversion), "used": len(rows), "coverage": coverage,
                "ms": (time.monotonic() - started) * 1000.0}

    def _values(self, board: chess.Board, moves: Sequence[chess.Move], nodes: int,
                seconds: float) -> dict[str, float] | None:
        """{uci: value} of every candidate in this position, or None when it cannot be had."""
        legal = [move for move in moves if board.is_legal(move)]
        rated: dict[str, float] = {}
        if legal:
            rated = self._rate(board, legal, nodes, seconds)
            if rated is None:
                return None
        return candidate_values(board, moves, rated)

    def _rate(self, board: chess.Board, moves: Sequence[chess.Move], nodes: int,
              seconds: float) -> dict[str, float] | None:
        """{uci: win probability for the side to move} from one engine call; None after trouble (a restart, or
        the end of an engine that hangs)."""
        try:
            infos = self.engine.analyse(board, chess.engine.Limit(nodes=nodes, time=seconds), multipv=len(moves),
                                        root_moves=list(moves))
        except (asyncio.TimeoutError, TimeoutError) as error:  # no answer in time: it gets no second chance
            self._problem(f"engine hung on {board.fen()}: {error!r}; killed, no more advice in this game")
            self._kill()
            return None
        except Exception as error:  # noqa: BLE001 - a position it dies on, a dead process
            if self.restarts >= MAX_RESTARTS:
                self._problem(f"engine failed on {board.fen()}: {error!r}; given up after {self.restarts} restarts")
                self.close()
                return None
            self._problem(f"engine failed on {board.fen()}: {error!r}; restarting")
            self.restarts += 1
            self._start()
            return None
        return {info["pv"][0].uci(): win_probability(info["score"].pov(board.turn).score(mate_score=MATE_SCORE))
                for info in infos if info.get("pv") and "score" in info}
