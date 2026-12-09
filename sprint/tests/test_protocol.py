"""The stdin/stdout loop must follow the arena protocol exactly, whatever the player does."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import chess
import pytest

from sprint.bot.protocol import run
from sprint.data.build_dataset import replay_frames

GAMES = Path(__file__).parent / "fixtures" / "games_small.jsonl"
MOVE_LINE = re.compile(r"move [a-h][1-8][a-h][1-8][qrbn]?")


def _game() -> dict:
    return json.loads(GAMES.read_text().splitlines()[0])


def _transcript(record: dict, side: chess.Color) -> tuple[str, list[str]]:
    """What the referee would send ``side`` for this game, and the moves it expects back."""
    frames = list(replay_frames(record["moves"]))
    lines = ["fow", f"{'w' if side else 'b'} 180 2"]
    expected = []
    for ply, uci in enumerate(record["moves"]):
        lines.append(frames[ply].white if side else frames[ply].black)
        if (ply % 2 == 0) == bool(side):
            lines.append(f"{record['clocks'][ply][0 if side else 1]:.9f}")
            expected.append(uci)
    return "\n".join(lines) + "\n", expected


class Replayer:
    """Plays back a recorded game and remembers how it was driven."""

    def __init__(self, moves: list[str]) -> None:
        self.moves = list(moves)
        self.events: list[str] = []

    def observe(self, view: str) -> None:
        self.events.append("observe")

    def choose(self, clock: float) -> chess.Move:
        self.events.append(f"choose {clock:.3f}")
        return chess.Move.from_uci(self.moves.pop(0))

    def record(self, move: chess.Move) -> None:
        self.events.append(f"record {move.uci()}")


@pytest.mark.parametrize("side", [chess.WHITE, chess.BLACK])
def test_replays_a_real_game_with_exactly_one_line_per_prompt(side: chess.Color) -> None:
    record = _game()
    text, expected = _transcript(record, side)
    seen: dict[str, object] = {}

    def factory(color: chess.Color, base: float, increment: float) -> Replayer:
        seen.update(color=color, base=base, increment=increment)
        seen["player"] = Replayer(expected)
        return seen["player"]

    out = io.StringIO()
    run(factory, io.StringIO(text), out, io.StringIO())
    lines = out.getvalue().splitlines()
    assert lines[0] == "ready"
    assert lines[1:] == [f"move {uci}" for uci in expected]
    assert (seen["color"], seen["base"], seen["increment"]) == (side, 180.0, 2.0)

    events = seen["player"].events
    # Every observation is delivered, in order, before the decision it precedes,
    # and each decision is followed by a record of the move that was sent.
    assert events.count("observe") == len(record["moves"])
    decisions = [index for index, event in enumerate(events) if event.startswith("choose")]
    assert all(events[index + 1].startswith("record ") for index in decisions)
    assert [events[index + 1][7:] for index in decisions] == expected
    first_clock = record["clocks"][0 if side else 1][0 if side else 1]
    assert events[decisions[0]] == f"choose {first_clock:.3f}"


class Broken(Replayer):
    def __init__(self, failure: str) -> None:
        super().__init__([])
        self.failure = failure

    def choose(self, clock: float) -> chess.Move:
        if self.failure == "raise":
            raise RuntimeError("search blew up")
        if self.failure == "illegal":
            return chess.Move.from_uci("a1h8")
        return None  # type: ignore[return-value]

    def observe(self, view: str) -> None:
        if self.failure == "observe":
            raise RuntimeError("belief update blew up")


@pytest.mark.parametrize("failure", ["raise", "illegal", "none", "observe"])
def test_a_failing_player_still_answers_with_a_legal_move(failure: str) -> None:
    record = _game()
    frames = list(replay_frames(record["moves"]))
    text = "fow\nw 180 2\n" + frames[0].white + "\n179.5\n"
    out, err = io.StringIO(), io.StringIO()
    run(lambda *_: Broken(failure), io.StringIO(text), out, err)
    lines = out.getvalue().splitlines()
    assert lines[0] == "ready" and len(lines) == 2
    assert MOVE_LINE.fullmatch(lines[1])
    board = chess.Board()
    assert chess.Move.from_uci(lines[1][5:]) in board.pseudo_legal_moves
    assert err.getvalue()  # the problem is reported on stderr, never on stdout


def test_factory_failure_still_says_ready_and_plays() -> None:
    record = _game()
    frames = list(replay_frames(record["moves"]))

    def factory(*_: object) -> Replayer:
        raise RuntimeError("model file missing")

    out = io.StringIO()
    run(factory, io.StringIO("fow\nb 180 2\n" + frames[0].black + "\n" + frames[1].black + "\n180\n"), out, io.StringIO())
    lines = out.getvalue().splitlines()
    assert lines[0] == "ready" and MOVE_LINE.fullmatch(lines[1]) and len(lines) == 2


def test_wrong_header_or_early_eof_prints_nothing_harmful() -> None:
    for text in ("", "chess\nw 180 2\n", "fow\n"):
        out = io.StringIO()
        run(lambda *_: Replayer([]), io.StringIO(text), out, io.StringIO())
        assert out.getvalue() in ("", "ready\n")
    out = io.StringIO()
    run(lambda *_: Replayer([]), io.StringIO("fow\nw 180 2\n"), out, io.StringIO())
    assert out.getvalue() == "ready\n"


def test_unknown_lines_are_ignored_not_echoed() -> None:
    record = _game()
    frames = list(replay_frames(record["moves"]))
    text = "fow\nw 180 2\n\ngarbage line\n" + frames[0].white + "\n42\n"
    out = io.StringIO()
    run(lambda *_: Replayer([record["moves"][0]]), io.StringIO(text), out, io.StringIO())
    assert out.getvalue() == f"ready\nmove {record['moves'][0]}\n"
