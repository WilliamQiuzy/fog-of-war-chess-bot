"""tools/demo_record.py and tools/demo_render.py: the record of a game and the pictures made from it.

    python -m pytest -p no:cacheprovider tools/test_demo.py

No bot is started: the referee loop is driven by players that read their moves from a list, and the pictures
are drawn from a record written by hand.  The drawing tests need Pillow and are skipped without it.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import chess
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import demo_record  # noqa: E402

START = "RNBQKBNRPPPPPPPP" + "-" * 32 + "pppppppprnbqkbnr"


def test_the_package_script_gives_the_playing_options() -> None:
    found = demo_record.ladder_arguments()
    assert len(found["options"]) == 23
    assert found["options"]["belief_particles"] == 40000 and found["options"]["unaware"] == 0.3
    assert found["guide"] == {"weight_strength": 0.0}
    assert (found["variety"], found["repertoire"]) == (6, "triangle")


def test_a_script_without_options_is_refused(tmp_path: Path) -> None:
    script = tmp_path / "package.sh"
    script.write_text("#!/bin/sh\n# --option a=1 in a comment does not count\nexec python -m something --variety 2\n")
    with pytest.raises(ValueError, match="no --option"):
        demo_record.ladder_arguments(script)
    script.write_text("exec python -m something --option broken\n")
    with pytest.raises(ValueError, match="NAME=VALUE"):
        demo_record.ladder_arguments(script)


def _key(changes: dict[int, str]) -> str:
    squares = list(START)
    for square, symbol in changes.items():
        squares[square] = symbol
    return "".join(squares) + "/w/KQkq/-"


def test_marginals_weigh_the_particles() -> None:
    # Black's king's knight: at home (g8 = 62) in a quarter of the weight, on f6 (45) in the rest.
    particles = [(_key({}), 1.0), (_key({62: "-", 45: "n"}), 3.0)]
    belief = demo_record.marginals(particles, chess.BLACK)
    assert belief[62] == {"n": 0.25} and belief[45] == {"n": 0.75}
    assert belief[60] == {"k": 1.0}
    assert belief[4] == {}  # White's own king is no enemy piece
    assert demo_record.marginals(particles, chess.WHITE)[4] == {"K": 1.0}
    assert demo_record.marginals([], chess.BLACK) == [{} for _ in range(64)]


def test_marginals_leave_out_shares_too_small_to_draw() -> None:
    particles = [(_key({}), 999.0), (_key({62: "-", 45: "n"}), 1.0)]
    belief = demo_record.marginals(particles, chess.BLACK)
    assert 45 not in [square for square, entry in enumerate(belief) if entry]
    assert belief[62] == {"n": 0.999}


def test_located_is_the_mean_belief_in_the_unseen_men() -> None:
    board = "".join(_key({62: "-", 45: "n"})[:64])
    view = "".join("?" if square >= 32 else symbol for square, symbol in enumerate(board))
    assert len(demo_record.hidden_enemies(board, view, chess.BLACK)) == 16
    belief = demo_record.marginals([(_key({}), 1.0), (_key({62: "-", 45: "n"}), 3.0)], chess.BLACK)
    # fifteen men certain, the knight on f6 at 0.75
    assert demo_record.located(belief, board, view, chess.BLACK) == pytest.approx((15 + 0.75) / 16, abs=1e-4)
    assert demo_record.located(belief, board, board, chess.BLACK) is None  # nothing out of sight


def _needs_starter() -> None:
    if not (demo_record.ROOT / "starter" / "referee.py").exists():
        pytest.skip("the starter kit is not fetched (python tools/fetch_deps.py starter)")


class Scripted:
    """A player that answers from a list and notes what it was shown."""

    def __init__(self, moves: list[str]) -> None:
        self.moves, self.views, self.recorded = list(moves), [], []

    def observe(self, view: str) -> None:
        self.views.append(view)

    def choose(self, clock: float) -> chess.Move:
        return chess.Move.from_uci(self.moves.pop(0))

    def record(self, move: chess.Move) -> None:
        self.recorded.append(move.uci())


def test_play_follows_the_referee_to_a_king_left_open() -> None:
    _needs_starter()
    white, black = Scripted(["e2e4", "d1h5"]), Scripted(["f7f6", "a7a6"])
    record = demo_record.play({chess.WHITE: white, chess.BLACK: black}, {chess.WHITE: None, chess.BLACK: None},
                              base=60, increment=1, max_plies=50)
    assert (record["result"], record["reason"]) == ("1-0", "King capturable")
    assert [frame["move"] for frame in record["frames"]] == ["e2e4", "f7f6", "d1h5", "a7a6", None]
    assert record["frames"][0]["board"] == START and record["frames"][0]["black"].count("?") > 0
    assert white.recorded == ["e2e4", "d1h5"] and len(white.views) == 4  # every ply is shown to both sides
    # ... each its own view: White's first shows nothing beyond the fourth rank, Black's nothing below the fifth
    assert white.views[0][:16] == START[:16] and set(white.views[0][32:]) == {"?"}
    assert black.views[0][48:] == START[48:] and set(black.views[0][:32]) == {"?"}
    assert [frame["white"] for frame in record["frames"][:-1]] == white.views
    assert [frame["black"] for frame in record["frames"][:-1]] == black.views
    assert "mind" not in record["frames"][0]  # nothing is read from a player that is no ladder bot


def test_play_stops_at_an_illegal_move_and_at_the_ply_limit() -> None:
    _needs_starter()
    record = demo_record.play({chess.WHITE: Scripted(["e2e5"]), chess.BLACK: Scripted([])},
                              {chess.WHITE: None, chess.BLACK: None}, base=60, increment=1, max_plies=50)
    assert (record["result"], record["reason"]) == ("0-1", "Illegal move: e2e5")
    record = demo_record.play({chess.WHITE: Scripted(["e2e4"]), chess.BLACK: Scripted(["e7e5"])},
                              {chess.WHITE: None, chess.BLACK: None}, base=60, increment=1, max_plies=2)
    assert (record["result"], record["reason"], len(record["frames"])) == ("1/2-1/2", "Move limit reached", 3)
    # a game that ends on the very ply of the limit has ended: the referee looks at the position first
    record = demo_record.play({chess.WHITE: Scripted(["e2e4", "d1h5"]), chess.BLACK: Scripted(["f7f6", "a7a6"])},
                              {chess.WHITE: None, chess.BLACK: None}, base=60, increment=1, max_plies=4)
    assert (record["result"], record["reason"]) == ("1-0", "King capturable")


def test_play_keeps_the_record_when_a_player_raises() -> None:
    _needs_starter()
    record = demo_record.play({chess.WHITE: Scripted(["e2e4"]), chess.BLACK: Scripted(["e7e5"])},  # White has no second move
                              {chess.WHITE: None, chess.BLACK: None}, base=60, increment=1, max_plies=50)
    assert record["result"] == "*" and record["reason"].startswith("Recording stopped: White raised IndexError")
    assert [frame["move"] for frame in record["frames"]] == ["e2e4", "e7e5", None]


def test_play_times_the_mover_and_adds_the_increment() -> None:
    _needs_starter()

    class Slow(Scripted):
        def choose(self, clock: float) -> chess.Move:
            self.clock = clock
            return super().choose(clock)
    white, black = Slow(["e2e4", "d2d4"]), Slow(["e7e5", "d7d5"])
    record = demo_record.play({chess.WHITE: white, chess.BLACK: black}, {chess.WHITE: None, chess.BLACK: None},
                              base=60, increment=5, max_plies=4)
    assert 64.5 < white.clock <= 65.0  # its second move: the base less a moment, plus one increment
    assert record["frames"][-1]["clocks"][0] > 69.0

    class TooSlow(Scripted):
        def choose(self, clock: float) -> chess.Move:
            import time
            time.sleep(0.05)
            return super().choose(clock)
    record = demo_record.play({chess.WHITE: TooSlow(["e2e4"]), chess.BLACK: Scripted([])},
                              {chess.WHITE: None, chess.BLACK: None}, base=0.01, increment=0, max_plies=4)
    assert (record["result"], record["reason"]) == ("0-1", "Time forfeit")


class FakeEngine:
    def __init__(self, particles: list[tuple[str, float]]) -> None:
        self._particles = particles

    def particles(self) -> list[tuple[str, float]]:
        return self._particles

    def weight_of(self, fen: str) -> float:
        return 0.25

    def last_decision(self) -> dict:
        return {"top": [{"m": "g1f3", "v": 0.1, "q": 0.2}, {"m": "e2e4", "v": 0.3, "q": 0.1}]}


class FakeBot:
    def __init__(self, engine: FakeEngine | None) -> None:
        self.engine = engine


def test_mind_of_reads_belief_report_and_candidates() -> None:
    board = chess.Board()
    view = START[:32] + "?" * 32
    log = io.StringIO('[search_bot] note\n{"depth":4,"value":0.12,"nodes":1000,"sent":"g1f3","rss":300}\n')
    bot = FakeBot(FakeEngine([(_key({}), 1.0), (_key({62: "-", 45: "n"}), 3.0)]))
    mind = demo_record.mind_of(bot, board, view, chess.WHITE, log)
    assert mind["particles"] == 2 and mind["truth"] == 0.25 and mind["hidden"] == 16
    assert mind["located"] == pytest.approx((15 + 0.25) / 16, abs=1e-4)  # the knight is at home on the true board
    assert mind["report"] == {"depth": 4, "value": 0.12, "nodes": 1000}
    assert [entry["move"] for entry in mind["top"]] == ["g1f3", "e2e4"]  # in the order the search preferred them
    assert dict(mind["belief"])[45] == {"n": 0.75}
    assert demo_record.mind_of(FakeBot(None), board, view, chess.WHITE, log) is None


def test_mind_of_black_counts_white_men_as_the_enemy() -> None:
    board = chess.Board()
    board.push_san("e4")  # the true board: White's pawn on e4; the belief has it there in a quarter of the weight
    view = "?" * 32 + START[32:]
    with_e4 = "".join("-" if square == 12 else "P" if square == 28 else symbol for square, symbol in enumerate(START))
    bot = FakeBot(FakeEngine([(with_e4 + "/b/KQkq/-", 1.0), (_key({}), 3.0)]))
    mind = demo_record.mind_of(bot, board, view, chess.BLACK, io.StringIO())
    assert mind["hidden"] == 16 and dict(mind["belief"])[28] == {"P": 0.25} and dict(mind["belief"])[12] == {"P": 0.75}
    assert 60 not in dict(mind["belief"])  # Black's own king is no enemy
    assert mind["located"] == pytest.approx((15 + 0.25) / 16, abs=1e-4)
    assert demo_record.hidden_enemies(demo_record.board_string(board), view, chess.WHITE)[:3] == [0, 1, 2]
    assert "report" not in mind  # no log line yet


# ---- pictures ---------------------------------------------------------------------------------------------


def _record() -> dict:
    """Two moves of White with a belief, Black's answers without, and a final position with the king open."""
    view = START[:32] + "?" * 32
    belief = [[square, {START[square]: 1.0}] for square in range(48, 64) if square != 62] + [[62, {"n": 0.25}],
                                                                                           [45, {"n": 0.75}]]

    def mind(value: float) -> dict:
        return {"belief": belief, "particles": 1200, "truth": 0.0004, "located": 0.95, "hidden": 16,
                "report": {"depth": 4, "value": value, "nodes": 2_500_000}, "top": []}
    boards = [START]
    position = chess.Board()
    for uci in ("e2e4", "f7f6", "d1h5", "a7a6"):
        position.push(chess.Move.from_uci(uci))
        boards.append(demo_record.board_string(position))
    frames = [
        {"ply": 0, "board": boards[0], "white": view, "black": view, "move": "e2e4", "mind": mind(0.1)},
        {"ply": 1, "board": boards[1], "white": view, "black": view, "move": "f7f6"},
        {"ply": 2, "board": boards[2], "white": view, "black": view, "move": "d1h5", "mind": mind(0.6)},
        {"ply": 3, "board": boards[3], "white": view, "black": view, "move": "a7a6"},
        {"ply": 4, "board": boards[4], "white": view, "black": view, "move": None},
    ]
    return {"white": "ladder bot v16", "black": "ladder bot v16", "result": "1-0", "reason": "King capturable",
            "timeControl": {"baseSeconds": 180, "incrementSeconds": 2}, "frames": frames}


@pytest.fixture()
def render():
    pytest.importorskip("PIL", reason="Pillow is not installed")
    import demo_render
    return demo_render


def test_decisions_are_the_heros_moves_with_the_move_before(render) -> None:
    turns = render.decisions(_record(), chess.WHITE)
    assert [(turn.number, turn.frame["move"]) for turn in turns] == [(1, "e2e4"), (2, "d1h5")]
    assert turns[0].before is None and turns[1].before["move"] == "f7f6"
    with pytest.raises(ValueError, match="no belief for Black"):
        render.decisions(_record(), chess.BLACK)


def test_a_picture_has_the_film_size_and_shows_the_belief(render) -> None:
    record = _record()
    turns = render.decisions(record, chess.WHITE)
    picture = render.render(record, chess.WHITE, turns, 1)
    assert picture.size == (render.WIDTH, render.HEIGHT) and picture.mode == "RGB"
    # the belief board: f6 (believed at 75%) carries the heat colour, f5 (nothing believed) stays fog
    left = render.MARGIN + 2 * (render.BOARD + render.GAP)
    f6 = picture.getpixel((left + 5 * render.SQUARE + 6, render.BOARD_TOP + 2 * render.SQUARE + 40))
    f5 = picture.getpixel((left + 5 * render.SQUARE + 6, render.BOARD_TOP + 3 * render.SQUARE + 40))
    assert f6[0] > f6[2] + 40  # warm
    assert max(f5) < 80  # dark
    finished = render.render(record, chess.WHITE, turns, 1, finished=True)
    assert finished.size == picture.size and finished.tobytes() != picture.tobytes()


def test_the_board_is_turned_for_a_black_hero(render) -> None:
    step = render.SQUARE * render.K
    assert render.cell(chess.A1, chess.WHITE) == (0, 7 * step) and render.cell(chess.H8, chess.WHITE) == (7 * step, 0)
    assert render.cell(chess.A1, chess.BLACK) == (7 * step, 0) and render.cell(chess.H8, chess.BLACK) == (0, 7 * step)
    # Black's belief of White's king's knight: at home (g1) in a quarter of the weight, on f3 in the rest
    view = "?" * 32 + START[32:]
    belief = [[square, {START[square]: 1.0}] for square in range(16) if square != 6] + [[6, {"N": 0.25}], [21, {"N": 0.75}]]
    frame = {"ply": 1, "board": START, "white": START[:32] + "?" * 32, "black": view, "move": "e7e5",
             "mind": {"belief": belief, "particles": 2, "truth": 0.25, "located": 0.95, "hidden": 16}}
    board = render.believed_board(frame, chess.BLACK, None)

    def at(square: int, dx: int, dy: int) -> tuple[int, ...]:
        x, y = render.cell(square, chess.BLACK)
        return board.getpixel((x + dx * render.K, y + dy * render.K))
    assert at(chess.F3, 6, 40)[0] > at(chess.F3, 6, 40)[2] + 40  # believed there: warm
    assert max(at(chess.F4, 6, 40)[:3]) < 80  # nothing believed: fog
    assert at(chess.G1, 1, 24)[:3] == render.TRUTH  # White's knight really stands on g1: framed
    assert at(chess.F3, 1, 24)[:3] != render.TRUTH and at(chess.G8, 1, 24)[:3] != render.TRUTH  # not there; not an enemy


def test_the_final_picture_does_not_promise_an_arrow_it_does_not_draw(render) -> None:
    record = _record()
    turns = render.decisions(record, chess.WHITE)
    drawn = {**record, "result": "1/2-1/2", "reason": "Threefold repetition"}
    won, level = (render.render(game, chess.WHITE, turns, 1, finished=True) for game in (record, drawn))
    box = (render.MARGIN, render.BOARD_TOP, render.MARGIN + render.BOARD, render.BOARD_TOP + render.BOARD)

    def reddish(picture) -> int:
        data = picture.crop(box).tobytes()
        return sum(1 for at in range(0, len(data), 3) if data[at] > 200 and data[at + 1] < 150 and data[at + 2] < 150)
    assert reddish(won) > 500 and reddish(level) == 0


def test_the_final_position_names_the_capture_of_the_king(render) -> None:
    record = _record()
    assert render.king_capture(record["frames"][-1]["board"], 4) == "h5e8"
    assert render.king_capture(START, 0) is None


def test_moves_are_named_without_check_marks_and_whatever_chess_would_say_of_them(render) -> None:
    record = _record()
    boards = [frame["board"] for frame in record["frames"]]
    assert [render.move_text(boards[ply], ply, uci) for ply, uci in enumerate(("e2e4", "f7f6", "d1h5", "a7a6"))] == \
        ["e4", "f6", "Qh5", "a6"]  # Qh5 gives check, and a6 leaves the king in it: neither is said
    position = chess.Board("r3k2r/1P6/8/3pP3/8/8/8/R3K1NR w KQkq d6 0 1")
    board = demo_record.board_string(position)
    assert render.move_text(board, 0, "e1c1") == "O-O-O" and render.move_text(board, 1, "e8g8") == "O-O"
    assert render.move_text(board, 0, "b7a8q") == "bxa8=Q" and render.move_text(board, 0, "e5d6") == "exd6"
    assert render.move_text(board, 0, "a1d1") == "Rd1" and render.move_text(board, 0, "h1h8") == "Rxh8"
    two_knights = demo_record.board_string(chess.Board("4k3/8/8/8/8/5N2/8/4KN2 w - - 0 1"))
    assert render.move_text(two_knights, 0, "f3d2") == "N3d2" and render.move_text(two_knights, 0, "e1e2") == "Ke2"
    assert render.move_text(board, 0, "c3c4") == "c3c4"  # no piece there: said as it was sent


def test_captions(render) -> None:
    assert render.big(2_500_000) == "2.5M" and render.big(41_000) == "41k" and render.big(12) == "12"
    line, note = render.search_line({"report": {"depth": 4, "value": 0.6, "nodes": 2_500_000}})
    assert line == "Search: depth 4, 2.5M positions, expects +0.60" and note is None
    assert render.search_line({"report": {"prep": {"move": "d2d4"}}})[1] == "played from the prepared table"
    assert render.search_line({"report": {"setup": "c7c6"}})[1] == "opening set-up move"
    assert render.search_line({"report": {"setup": "-", "eng": {"from": "a2a3", "to": "a2a3"}}})[1].endswith("agreed")
    assert "overruled the search's a2a3" in render.search_line({"report": {"eng": {"from": "a2a3", "to": "b2b3"}}})[1]
    assert render.search_line({}) == ("", None)


def test_a_film_keeps_only_what_changed(render, tmp_path: Path) -> None:
    record = _record()
    turns = render.decisions(record, chess.WHITE)
    pictures = [render.render(record, chess.WHITE, turns, index) for index in range(2)]
    frames = render.film_frames(pictures)
    assert frames[0].getextrema()[1] < render.TRANSPARENT  # the first picture is whole
    second = frames[1].tobytes()
    assert second.count(bytes([render.TRANSPARENT])) > len(second) // 2  # most of the second is "as before"
    path = tmp_path / "film.gif"
    render.save_gif(pictures, [100, 100], path)
    from PIL import Image
    with Image.open(path) as film:
        assert film.n_frames == 2 and film.size == (render.WIDTH, render.HEIGHT)
        film.seek(1)
        shown = film.convert("RGB")
    # played back, the second picture is whole again: exactly the picture on the film's palette
    assert shown.tobytes() == render.quantized(pictures)[1].convert("RGB").tobytes()


def test_the_command_line_writes_a_picture(render, tmp_path: Path) -> None:
    source = tmp_path / "game.json"
    source.write_text(json.dumps(_record()))
    assert render.main([str(source), "--still", str(tmp_path / "out" / "move.png"), "--at", "2"]) == 0
    assert (tmp_path / "out" / "move.png").stat().st_size > 10_000
    with pytest.raises(SystemExit):
        render.main([str(source)])
    with pytest.raises(SystemExit):
        render.main([str(source), "--still", str(tmp_path / "x.png"), "--at", "9"])
