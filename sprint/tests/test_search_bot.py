"""The search bot as a real process: full games through ``referee.run_match``.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider -rP \
        sprint/tests/test_search_bot.py

Environment:
    FOW_BOT_GAMES     games per opponent and colour (default 1: four games in all)
    FOW_BOT_PARALLEL  games played at the same time (default 2)
    FOW_BOT_BASE      base time in seconds (default 20)
    FOW_BOT_INCREMENT increment in seconds (default 0.2)
    FOW_BOT_ARGS      extra arguments for the bot, e.g. "--threads 1 --max-particles 5000"
    FOW_BOT_REPORT    also write every game's summary to this JSON file (and, as each
                      game ends, one line to the same path plus ".progress")

Every game must end by the rules: no illegal move, no time-out, no crash, and
no move that had to come from a fallback.  The score is reported, not asserted.
"""
from __future__ import annotations

import io
import json
import math
import multiprocessing
import os
import shlex
import sys
from collections import Counter
from pathlib import Path

import chess
import pytest

from sprint.bot.search_bot import (BOOK_BLACK, BOOK_WHITE, REPERTOIRES, SETUP_MOVES, SearchPlayer, TimePlan, book_for,
                                   book_line, move_seconds, particle_budget, search_seconds, split_options)
from sprint.search.pywrap import build_library
from sprint.search.testkit import referee

REPO = Path(__file__).resolve().parents[2]
GAMES = int(os.environ.get("FOW_BOT_GAMES", 1))
PARALLEL = int(os.environ.get("FOW_BOT_PARALLEL", 2))
BASE = float(os.environ.get("FOW_BOT_BASE", 20))
INCREMENT = float(os.environ.get("FOW_BOT_INCREMENT", 0.2))
BOT_ARGS = shlex.split(os.environ.get("FOW_BOT_ARGS", ""))
REPORT = os.environ.get("FOW_BOT_REPORT")
MAX_PLIES = 300
OPPONENTS = {"baseline": "baseline.py", "uniform_random": "uniform_random.py"}
RULE_REASONS = {"King capturable", "Threefold repetition", "50-move rule", "No legal moves", "Move limit reached"}
SCORE = {("1-0", True): 1.0, ("0-1", False): 1.0, ("1/2-1/2", True): 0.5, ("1/2-1/2", False): 0.5}


@pytest.fixture(scope="session", autouse=True)
def library() -> Path:
    return build_library()


def _bot_log(text: str) -> tuple[list[dict], list[str]]:
    """(statistics lines, every other line) of the bot's stderr."""
    stats, other = [], []
    for line in text.splitlines():
        try:
            entry = json.loads(line) if line.startswith("{") else None
        except json.JSONDecodeError:
            entry = None  # the first line of the retained tail may be cut
        if isinstance(entry, dict):
            stats.append(entry)
        elif line.strip():
            other.append(line)
    return stats, other


def _play(task: tuple[str, bool, int]) -> dict:
    opponent, white, index = task
    ours = [sys.executable, "-m", "sprint.bot.search_bot", "--seed", str(index + 1), *BOT_ARGS]
    theirs = [sys.executable, str(REPO / "starter" / OPPONENTS[opponent]), "--seed", str(1000 + index)]
    os.environ["PYTHONPATH"] = str(REPO)  # the bot is a module of this repository
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    replay = referee.run_match(
        ours if white else theirs, theirs if white else ours, base=BASE, increment=INCREMENT, max_plies=MAX_PLIES
    )
    frames = replay["frames"]
    side = "white" if white else "black"
    clock = 0 if white else 1
    mine = [ply for ply in range(1, len(frames)) if (ply % 2 == 1) == white]
    spent = [frames[ply - 1]["clocks"][clock] - frames[ply]["clocks"][clock] + INCREMENT for ply in mine]
    stats, other = _bot_log(replay.get("privateDiagnostics", {}).get(side, ""))
    problems = []
    if replay.get("failedSide") or replay["reason"] not in RULE_REASONS:
        problems.append(f"ended by {replay['reason']!r} (failed side {replay.get('failedSide')})")
    if any("[protocol]" in line or "[search_bot]" in line or "Traceback" in line for line in other):
        problems.append("the bot reported a problem: " + " | ".join(other[-3:]))
    if mine:
        if not stats:
            problems.append("no statistics line on stderr")
        elif stats[-1]["sent"] != frames[mine[-1]]["move"] or stats[-1]["n"] != len(mine):
            problems.append(f"the last statistics line {stats[-1]} is not about the last move")
        elif stats[-1]["fallbacks"]:
            problems.append(f"{stats[-1]['fallbacks']} moves came from the fallback")
    summary = {
        "opponent": opponent,
        "white": white,
        "index": index,
        "result": replay["result"],
        "reason": replay["reason"],
        "score": SCORE.get((replay["result"], white), 0.0),
        "plies": len(frames) - 1,
        "moves": len(mine),
        "seconds": sum(spent),
        "slowest": max(spent, default=0.0),
        "lowest_clock": min((frames[ply]["clocks"][clock] for ply in mine), default=BASE),
        "tail": stats[-40:],  # the stderr tail the referee keeps
        "problems": [f"{opponent} game {index} as {side}: {problem}" for problem in problems],
    }
    if REPORT:
        with open(REPORT + ".progress", "a", encoding="utf-8") as handle:
            handle.write(json.dumps({key: value for key, value in summary.items() if key != "tail"}) + "\n")
    return summary


def _summary(results: list[dict]) -> None:
    for opponent in OPPONENTS:
        for white in (True, False):
            games = [game for game in results if game["opponent"] == opponent and game["white"] == white]
            if not games:
                continue
            outcomes = Counter(game["score"] for game in games)
            reasons = Counter(game["reason"] for game in games)
            moves = sum(game["moves"] for game in games)
            depths = [entry["depth"] for game in games for entry in game["tail"] if "depth" in entry]
            degraded = [bool(entry.get("degraded")) for game in games for entry in game["tail"]]
            print(
                f"vs {opponent} as {'white' if white else 'black'}: {len(games)} games, "
                f"+{outcomes[1.0]} ={outcomes[0.5]} -{outcomes[0.0]} (score {sum(g['score'] for g in games):.1f}), "
                f"{sum(g['plies'] for g in games) / len(games):.0f} plies/game, "
                f"{sum(g['seconds'] for g in games) / max(1, moves):.3f} s/move, slowest move "
                f"{max(g['slowest'] for g in games):.2f} s, lowest clock {min(g['lowest_clock'] for g in games):.2f} s, "
                f"mean depth {sum(depths) / max(1, len(depths)):.2f}, degraded {sum(degraded)}/{len(degraded)} logged moves; "
                f"{dict(reasons)}"
            )


def test_full_games_against_the_starter_bots() -> None:
    tasks = [(opponent, white, index) for index in range(GAMES) for opponent in OPPONENTS for white in (True, False)]
    if PARALLEL <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        results = [_play(task) for task in tasks]
    else:
        with multiprocessing.get_context("fork").Pool(min(PARALLEL, len(tasks))) as pool:
            results = pool.map(_play, tasks, chunksize=1)
    print(f"time control {BASE:g}+{INCREMENT:g}, max {MAX_PLIES} plies, bot arguments {BOT_ARGS or '(defaults)'}")
    _summary(results)
    if REPORT:
        Path(REPORT).write_text(json.dumps(results, indent=1))
    problems = [problem for game in results for problem in game["problems"]]
    assert not problems, f"{len(problems)} problems; first: {problems[0]}"
    assert all(game["lowest_clock"] > 0 for game in results)


# --------------------------------------------------------------------------- the player without a process


def test_time_allowance_follows_the_clock() -> None:
    assert move_seconds(180.0) == pytest.approx(6.9)
    assert move_seconds(400.0) == 8.0  # capped
    assert move_seconds(180.0, 0.5) == pytest.approx(3.45)
    assert move_seconds(5.0) == pytest.approx(1.65)
    assert move_seconds(3.0) == pytest.approx(1.0)  # never more than clock - 2
    assert move_seconds(2.01) == move_seconds(1.0) == move_seconds(0.0) == 0.03  # nearly gone
    assert search_seconds(180.0, 1.0, 0.5) < move_seconds(180.0) - 0.5  # the belief update is part of the move
    assert search_seconds(2.5, 1.0, 1.0) == 0.03
    for clock in (0.0, 0.5, 2.0, 2.5, 10.0, 60.0, 180.0, 1000.0):
        assert 0.03 <= move_seconds(clock) <= max(0.03, min(8.0, clock - 2.0))


def test_a_time_plan_spends_more_of_a_full_clock_and_cannot_run_it_down() -> None:
    plan = TimePlan(share=0.06, base=1.2, cap=14.0)
    assert move_seconds(180.0, plan=plan) == pytest.approx(12.0)
    assert move_seconds(400.0, plan=plan) == 14.0  # capped
    assert move_seconds(180.0, 0.5, plan) == pytest.approx(6.0)
    assert move_seconds(3.0, plan=plan) == pytest.approx(1.0)  # never more than clock - 2
    assert search_seconds(180.0, 1.0, 0.5, plan) < move_seconds(180.0, plan=plan) - 0.5
    assert move_seconds(180.0, plan=TimePlan()) == move_seconds(180.0)  # the default plan is the old rule
    clock = 180.0
    for _ in range(400):  # every allowance used in full, 2 s back per move
        clock += 2.0 - move_seconds(clock, plan=plan)
    assert clock > 10.0
    for bad in ({"share": -0.1}, {"share": 0.9}, {"base": -1.0}, {"cap": 0.0}):
        with pytest.raises(ValueError):
            TimePlan(**bad)


def test_time_options_stay_with_the_player_and_the_rest_go_to_the_engine() -> None:
    plan, rest = split_options({"time_share": 0.06, "time_base": 1.2, "time_cap": 14, "max_depth": 3})
    assert plan == TimePlan(share=0.06, base=1.2, cap=14.0) and rest == {"max_depth": 3}
    assert split_options({}) == (TimePlan(), {})
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, log=log,
                          options={"time_share": 0.06, "time_cap": 14, "max_depth": 1})
    assert player.plan == TimePlan(share=0.06, cap=14.0) and player.engine.get_option("max_depth") == 1
    player.observe(referee.observation(referee.FowBoard(), chess.WHITE))
    player.choose(180.0)
    assert "problem" not in log.getvalue()
    assert json.loads(log.getvalue().splitlines()[-1])["budget"] > move_seconds(180.0)
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, log=log, options={"time_share": 7, "max_depth": 1})
    assert player.plan == TimePlan() and player.engine.get_option("max_depth") == 1  # a bad plan costs only itself
    assert "problem" in log.getvalue()


def test_particle_budget_shrinks_with_the_clock() -> None:
    """A big belief is worth its update time only while there is time; a slow update must never flag."""
    assert particle_budget(180.0, 100_000) == particle_budget(30.0, 100_000) == 100_000
    assert particle_budget(29.0, 100_000) == particle_budget(10.0, 100_000) == 20_000
    assert particle_budget(9.9, 100_000) == particle_budget(0.0, 100_000) == 5_000
    assert particle_budget(180.0, 3_000) == particle_budget(5.0, 3_000) == 3_000  # never above what was asked for
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=50_000, threads=1, budget_scale=0.05, log=log)
    player.observe(referee.observation(referee.FowBoard(), chess.WHITE))
    player.choose(180.0)
    assert player.engine.get_option("max_particles") == 50_000
    player.choose(12.0)
    assert player.engine.get_option("max_particles") == 20_000
    player.choose(3.0)
    assert player.engine.get_option("max_particles") == 5_000


def test_player_survives_a_broken_engine_and_stays_legal() -> None:
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.05, log=log)
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.WHITE))
    move = player.choose(30.0)
    assert move in referee.fow_moves(board)
    player.record(move)
    board.push(move)
    player.observe(referee.observation(board, chess.WHITE))
    board.push_uci("e7e5")
    player.observe(referee.observation(board, chess.WHITE))
    player.engine.close()  # from here on every engine call fails
    player.engine._handle = None
    for _ in range(3):
        move = player.choose(30.0)
        assert move in referee.fow_moves(board)
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.WHITE))
        replies = [reply for reply in referee.fow_moves(board) if not board.is_capture(reply)]
        board.push(replies[0])
        player.observe(referee.observation(board, chess.WHITE))
    lines, other = _bot_log(log.getvalue())
    assert lines[0]["fallbacks"] == 0 and lines[0]["depth"] >= 1 and lines[-1]["fallbacks"] >= 1
    assert any("[search_bot] problem" in line for line in other)


def test_prepare_runs_before_the_pending_observations_reach_the_belief() -> None:
    """A subclass sets the network's priors in prepare(); the belief must not have moved on yet."""
    seen = []

    class Guided(SearchPlayer):
        def prepare(self, clock: float) -> None:
            seen.append((self.engine.stats()["observations"], len(self.pending), clock))
            self.engine.set_square_prior([math.log(1 / 7)] * 448, 0.5, 0.0)
            self.engine.set_check_probability(0.25, 0.5)
            if len(seen) == 3:
                raise RuntimeError("network blew up")

    log = io.StringIO()
    player = Guided(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.05, log=log)
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.WHITE))
    assert player.engine.stats()["observations"] == 0  # held back until the move is asked for
    for turn in range(3):
        move = player.choose(30.0)
        assert move in referee.fow_moves(board)
        assert player.engine.stats()["observations"] == 1 + 2 * turn and not player.pending
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.WHITE))
        board.push(next(reply for reply in referee.fow_moves(board) if not board.is_capture(reply)))
        player.observe(referee.observation(board, chess.WHITE))
    assert seen == [(0, 1, 30.0), (1, 2, 30.0), (3, 2, 30.0)]
    lines, other = _bot_log(log.getvalue())
    assert all(line["fallbacks"] == 0 and line["depth"] >= 1 for line in lines)
    assert all(line["check_target"] == pytest.approx(0.125) and line["check_mass"] == 0.0 for line in lines)
    assert sum("network blew up" in line for line in other) == 1  # reported, and the move was still searched


def test_opening_variety_makes_seeded_games_differ_without_taking_risks() -> None:
    """Self-play between two deterministic bots repeats one game; --variety breaks that up."""

    def opening(seed: int, variety: int) -> list[str]:
        log = io.StringIO()
        player = SearchPlayer(chess.WHITE, seed=seed, max_particles=500, threads=1, budget_scale=0.03,
                              options={"max_depth": 2}, variety=variety, log=log)
        board = referee.FowBoard()
        played = []
        player.observe(referee.observation(board, chess.WHITE))
        for _ in range(4):
            move = player.choose(60.0)
            assert move in referee.fow_moves(board)
            played.append(move.uci())
            player.record(move)
            board.push(move)
            assert not board.is_attacked_by(chess.BLACK, board.king(chess.WHITE))
            player.observe(referee.observation(board, chess.WHITE))
            board.push(next(reply for reply in referee.fow_moves(board) if not board.is_capture(reply)))
            player.observe(referee.observation(board, chess.WHITE))
        lines, other = _bot_log(log.getvalue())
        assert not other and [line["sent"] for line in lines] == played
        assert all(line["fallbacks"] == 0 for line in lines)
        return played

    plain = [opening(seed, 0) for seed in (1, 2, 3)]
    assert plain[0] == plain[1] == plain[2]  # the seed alone changes nothing here
    varied = [opening(seed, 3) for seed in range(1, 7)]
    assert len({tuple(game) for game in varied}) >= 4
    assert opening(5, 3) == varied[4]  # but a seed still reproduces its game
    assert all(game[3:] != [] for game in varied)


def test_a_missing_library_is_an_error_not_a_compile_when_building_is_switched_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """In the arena the library comes from build.sh; compiling on the game clock would lose on time."""
    from sprint.search import pywrap

    built = []
    monkeypatch.delenv(pywrap.LIBRARY_ENV, raising=False)
    monkeypatch.setattr(pywrap, "DEFAULT_LIBRARY", tmp_path / pywrap.LIBRARY_NAME)
    for faster in ("POPCNT_LIBRARY", "AVX2_LIBRARY"):  # the copies an x86-64 host would load instead
        monkeypatch.setattr(pywrap, faster, tmp_path / getattr(pywrap, faster).name)
    monkeypatch.setattr(pywrap, "build_library", lambda: built.append(True))
    monkeypatch.setenv(pywrap.NO_BUILD_ENV, "1")
    with pytest.raises(pywrap.SearchError, match="not found"):
        pywrap.load_library()
    assert not built


def test_every_move_reports_the_peak_memory_of_the_process() -> None:
    """The arena kills a bot above 4 GiB; the private log must show how close a game came."""
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=1, max_particles=200, threads=1, budget_scale=0.03, log=log)
    player.observe(referee.observation(referee.FowBoard(), chess.WHITE))
    player.choose(30.0)
    lines, _ = _bot_log(log.getvalue())
    assert 10 <= lines[-1]["rss"] < 4096  # MiB: more than an empty interpreter, less than the limit


def test_book_lines_give_both_colours_two_sound_first_moves() -> None:
    lines = {(tuple(book_line(number, chess.WHITE)), tuple(book_line(number, chess.BLACK))) for number in range(400)}
    assert len(lines) > 350  # 400 pairs of a match hardly ever share an opening
    for white, black in lines:
        assert len(set(white)) == 2 and set(white) <= set(BOOK_WHITE)
        assert len(set(black)) == 2 and set(black) <= set(BOOK_BLACK)
    assert book_line(7, chess.WHITE) == book_line(7, chess.WHITE) != book_line(8, chess.WHITE)
    board = referee.FowBoard()  # every line can be played whatever the other side's line is
    for white in BOOK_WHITE:
        assert chess.Move.from_uci(white) in referee.fow_moves(board)


def test_a_book_can_be_kept_to_one_colour() -> None:
    # A match that measures Black's own opening still wants White's first moves spread out.
    assert book_for(7, None, chess.WHITE) == 7 and book_for(7, None, chess.BLACK) == 7
    assert book_for(7, "white", chess.WHITE) == 7 and book_for(7, "white", chess.BLACK) is None
    assert book_for(7, "black", chess.BLACK) == 7 and book_for(7, "black", chess.WHITE) is None
    assert book_for(None, "white", chess.WHITE) is None


def test_a_booked_player_opens_with_its_line_and_keeps_its_own_counsel_when_the_line_is_bad() -> None:
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=500, threads=1, budget_scale=0.03,
                          options={"max_depth": 2}, variety=6, book=11, log=log)
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.WHITE))
    for expected in book_line(11, chess.WHITE):
        move = player.choose(60.0)
        assert move.uci() == expected
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.WHITE))
        board.push(chess.Move.from_uci("a7a6" if board.fullmove_number == 1 else "h7h6"))
        player.observe(referee.observation(board, chess.WHITE))
    assert "problem" not in log.getvalue()

    def table(book_value: float, book_loss: float = 0.0) -> dict:
        return {"top": [{"m": "e2e4", "v": 0.10, "p": 0.0, "r": 0, "l": 0.0},
                        {"m": "g2g3", "v": book_value, "p": 0.0, "r": 0, "l": book_loss}]}

    class Engine:
        decision: dict = {}

        def last_decision(self) -> dict:
            return self.decision

    player.engine, player.book, player.moves = Engine(), ["g2g3"], 0
    player.engine.decision = table(0.05)
    assert player._from_book("e2e4") == "g2g3"  # a little worse: variety is the point
    player.engine.decision = table(-0.25)
    assert player._from_book("e2e4") == "e2e4"  # two pawns worse: not worth it
    player.engine.decision = table(0.10, book_loss=0.02)
    assert player._from_book("e2e4") == "e2e4"  # riskier for the king: never
    player.book = ["a2a4"]
    assert player._from_book("e2e4") == "e2e4"  # not a move here


def test_a_repertoire_player_builds_its_set_up_in_order_against_a_quiet_opponent() -> None:
    """--repertoire slav: Black's first moves are the set-up's, each logged as the plan; White has no set-up."""
    log = io.StringIO()
    player = SearchPlayer(chess.BLACK, seed=3, max_particles=500, threads=1, budget_scale=0.03,
                          options={"max_depth": 2}, variety=6, repertoire="slav", log=log)
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.BLACK))
    played = []
    for quiet in ("a2a3", "h2h3", "a3a4", "h3h4"):  # nothing Black sees, nothing that touches the set-up
        board.push(chess.Move.from_uci(quiet))
        player.observe(referee.observation(board, chess.BLACK))
        move = player.choose(60.0)
        assert move in referee.fow_moves(board)
        played.append(move.uci())
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.BLACK))
    assert played == list(REPERTOIRES["slav"][chess.BLACK].moves[:4]) == ["c7c6", "d7d5", "c8f5", "e7e6"]
    lines, other = _bot_log(log.getvalue())
    assert not other and [line["setup"] for line in lines] == played
    assert all(line["fallbacks"] == 0 for line in lines)
    white = SearchPlayer(chess.WHITE, seed=3, max_particles=200, threads=1, budget_scale=0.03, repertoire="slav",
                         log=io.StringIO())
    assert white.setup is None
    unknown = io.StringIO()
    assert SearchPlayer(chess.BLACK, max_particles=200, threads=1, repertoire="no such", log=unknown).setup is None
    assert "problem" in unknown.getvalue()  # a mistyped name still plays, and says so
    for colours in REPERTOIRES.values():  # every set-up move is the first move of one of that colour's own men
        for colour, setup in colours.items():
            assert all(chess.Board().color_at(chess.parse_square(uci[:2])) == colour for uci in setup.moves)


def test_the_triangle_set_up_sends_no_piece_where_none_of_ours_covers_it() -> None:
    """--repertoire triangle: the bishop stays at home, so a queen waiting unseen on d3 has nothing to take."""
    setup = REPERTOIRES["triangle"][chess.BLACK]
    assert setup.moves == ("c7c6", "d7d5", "e7e6", "b8d7", "g8f6") and setup.captures == REPERTOIRES["slav"][chess.BLACK].captures
    built = chess.Board()
    for uci in setup.moves:  # each piece lands on a square one of our men covers; "slav" puts its bishop on f5 bare
        built.turn = chess.BLACK
        move = chess.Move.from_uci(uci)
        built.push(move)
        assert built.piece_type_at(move.to_square) == chess.PAWN or built.is_attacked_by(chess.BLACK, move.to_square)
    log = io.StringIO()
    player = SearchPlayer(chess.BLACK, seed=3, max_particles=500, threads=1, budget_scale=0.03,
                          options={"max_depth": 2}, variety=6, repertoire="triangle", log=log)
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.BLACK))
    played = []
    for hidden in ("d2d4", "c2c3", "d1d3", "c1f4", "b1d2"):  # the line that took the "slav" bishop on f5, move four
        board.push(chess.Move.from_uci(hidden))
        player.observe(referee.observation(board, chess.BLACK))
        move = player.choose(60.0)
        assert move in referee.fow_moves(board)
        played.append(move.uci())
        player.record(move)
        board.push(move)
        player.observe(referee.observation(board, chess.BLACK))
        # Whatever White can take now, one of our men takes back ("slav" fails here: d3f5 after its third move).
        assert all(board.is_attacked_by(chess.BLACK, taking.to_square)
                   for taking in referee.fow_moves(board) if board.piece_at(taking.to_square))
    assert played == list(setup.moves)
    assert board.piece_at(chess.C8) == chess.Piece(chess.BISHOP, chess.BLACK) and board.piece_at(chess.D3).piece_type == chess.QUEEN
    lines, other = _bot_log(log.getvalue())
    assert not other and [line["setup"] for line in lines] == played


def test_a_set_up_move_waits_for_its_turn_and_yields_to_the_search_and_to_a_capture_on_d5() -> None:
    def entry(uci: str, value: float, loss: float = 0.0) -> dict:
        return {"m": uci, "v": value, "p": 0.0, "r": 0, "l": loss}

    class Engine:
        decision: dict = {}

        def last_decision(self) -> dict:
            return self.decision

    player = SearchPlayer(chess.BLACK, max_particles=200, threads=1, repertoire="slav", log=io.StringIO())
    board = referee.FowBoard()
    player.observe(referee.observation(board, chess.BLACK))
    board.push(chess.Move.from_uci("e2e4"))
    player.observe(referee.observation(board, chess.BLACK))
    player.engine = Engine()
    player.engine.decision = {"top": [entry("d8a5", 0.10), entry("c7c6", 0.05), entry("d7d5", 0.09)]}
    assert player._from_setup("d8a5") == "c7c6"  # the first of the set-up, though the search likes two others more
    player.engine.decision = {"top": [entry("d8a5", 0.10), entry("c7c6", -0.13), entry("d7d5", 0.09)]}
    assert player._from_setup("d8a5") == "c7c6"  # a pawn and a half worse by the search's taste: still the set-up
    player.engine.decision = {"top": [entry("d8a5", 0.10), entry("c7c6", -0.19), entry("d7d5", 0.09)]}
    assert player._from_setup("d8a5") is None  # a knight for a pawn worse: the search decides; d7d5 stays in line
    player.engine.decision = {"top": [entry("d8a5", 0.10), entry("c7c6", 0.10, loss=0.02), entry("d7d5", 0.09)]}
    assert player._from_setup("d8a5") is None  # riskier for the king: never
    player.engine.decision = {"top": [entry("d8a5", 0.10), {**entry("c7c6", 0.10), "f": 0}, entry("d7d5", 0.09)]}
    assert player._from_setup("d8a5") is None  # dropped before the last depth: its value is an old one
    player.engine.decision = {}
    assert player._from_setup("d8a5") is None  # a table it cannot read: the search's move stands
    for own, reply in (("c7c6", "d2d4"), ("d7d5", "e4d5")):
        board.push(chess.Move.from_uci(own))
        player.observe(referee.observation(board, chess.BLACK))
        board.push(chess.Move.from_uci(reply))
        player.observe(referee.observation(board, chess.BLACK))
        player.moves += 1
    player.engine.decision = {"top": [entry("d8d5", 0.10), entry("c8f5", 0.08), entry("c6d5", 0.09)]}
    assert player._from_setup("d8d5") == "c6d5"  # the pawn takes back on d5 before anything else, not the queen
    player.engine.decision = {"top": [entry("d8d5", 0.10), entry("c8f5", 0.08), entry("e7e6", 0.09)]}
    assert player._from_setup("d8d5") == "c8f5"  # c7 and d7 have moved: the bishop is next, before the e-pawn
    player.engine.decision = {"top": [entry("d8d5", 0.10), entry("c8f5", 0.08), entry("c6d5", -0.25)]}
    assert player._from_setup("d8d5") == "c8f5"  # the search objects to taking back: the set-up goes on without it
    guarded = player.tracker.current
    player.tracker.current = guarded[:chess.C4] + "P" + guarded[chess.C4 + 1:]  # a pawn in view that covers d5
    player.engine.decision = {"top": [entry("d8d5", 0.10), entry("c8f5", 0.08), entry("c6d5", 0.09)]}
    assert player._from_setup("d8d5") == "c6d5"  # pawn takes pawn where a pawn takes back: an exchange, not a loss
    # The queen took back after all and stands on d5: its quiet move to e4 is not the set-up's capture d5e4.
    taken = chess.Board("rnb1kbnr/pp2pppp/2p5/3q4/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 4")
    player.tracker.current = referee.observation(taken, chess.BLACK)
    player.engine.decision = {"top": [entry("d5e4", 0.10), entry("c8f5", 0.08)]}
    assert player._from_setup("d5e4") == "c8f5"
    # Later: only the king's knight is left to bring out, and a White pawn has come to e5 in view.
    built = chess.Board("r2qkbnr/pp1n1ppp/2p1p3/3pPb2/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 6")
    player.tracker.current = referee.observation(built, chess.BLACK)
    assert player.tracker.current[chess.E5] == "P"
    player.engine.decision = {"top": [entry("d8a5", 0.10), entry("g8f6", 0.10), entry("f8e7", 0.10)]}
    assert player._from_setup("d8a5") is None  # a knight onto a square that pawn attacks: never
    built.remove_piece_at(chess.E5)
    player.tracker.current = referee.observation(built, chess.BLACK)
    assert player._from_setup("d8a5") == "g8f6"
    player.moves = SETUP_MOVES - 1
    assert player._from_setup("d8a5") == "g8f6"
    player.moves = SETUP_MOVES
    assert player._from_setup("d8a5") is None  # an unfinished set-up is dropped after that many moves


def test_a_set_up_move_that_cannot_be_played_is_not_logged_as_played() -> None:
    class Engine:
        def set_option(self, name: str, value: float) -> None:
            pass

        def observe(self, view: str) -> None:
            pass

        def choose(self, clock: float, budget: float) -> tuple[str, dict]:
            return "d8a5", {}

        def last_decision(self) -> dict:  # a table that lists a move the rules do not allow here
            return {"top": [{"m": "d8a5", "v": 0.1, "p": 0.0, "r": 0, "l": 0.0},
                            {"m": "c7c6", "v": 0.1, "p": 0.0, "r": 0, "l": 0.0}]}

    log = io.StringIO()
    player = SearchPlayer(chess.BLACK, max_particles=200, threads=1, repertoire="slav", log=log)
    player.engine = Engine()
    blocked = chess.Board("r1bqkbnr/pppppppp/2n5/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")  # the knight stands on c6
    player.observe(referee.observation(blocked, chess.BLACK))
    move = player.choose(60.0)
    lines, other = _bot_log(log.getvalue())
    assert move in referee.fow_moves(blocked) and move.uci() != "c7c6"
    assert lines[-1]["fallbacks"] == 1 and lines[-1]["setup"] == "-" and any("not legal" in text for text in other)


def test_the_belief_size_can_come_with_the_options() -> None:
    # A packaged bot is configured by options alone; the belief's cap is the player's to set,
    # because the player shrinks it when the clock runs short.
    log = io.StringIO()
    player = SearchPlayer(chess.WHITE, seed=3, max_particles=500, threads=1, budget_scale=0.03, log=log,
                          options={"belief_particles": 60_000, "max_depth": 1})
    assert player.max_particles == 60_000
    player.observe(referee.observation(referee.FowBoard(), chess.WHITE))
    player.choose(180.0)
    assert player.engine.get_option("max_particles") == 60_000 and player.engine.get_option("max_depth") == 1
    player.choose(12.0)
    assert player.engine.get_option("max_particles") == 20_000
    assert "problem" not in log.getvalue()


def test_the_player_tells_the_network_who_the_opponent_probably_is() -> None:
    import io

    import numpy as np

    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation

    # The two-unit network of test_search_oppnet: team 0 likes ...d5, team 1 likes ...a6, the last row is anybody.
    liking, first, second = 3.0, 2, 2
    flat = np.zeros(pywrap.opp_flat_size(first, second), dtype=np.float32)
    dense = pywrap.OPP_TOKENS * first + first
    flat[dense + 0], flat[dense + 3] = 1.0, 1.0
    out = dense + second * first + second
    flat[out + (11 * 64 + 27) * second + 0] = liking
    flat[out + (8 * 64 + 16) * second + 1] = liking
    teams = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)
    player = SearchPlayer(chess.WHITE, log=io.StringIO(), options={"prior_floor": 0.0, "max_depth": 1},
                          opponent_net=(first, second, flat), opponent_teams=teams)
    board = FowBoard()
    player.observe(observation(board, chess.WHITE))
    player.choose(60.0)
    assert player.opponent_guess is None            # nothing seen of them yet
    player.record(chess.Move.from_uci("e2e4"))
    board.push_uci("e2e4")
    player.observe(observation(board, chess.WHITE))
    board.push_uci("d7d5")
    player.observe(observation(board, chess.WHITE))
    player.choose(60.0)
    best, share = player.opponent_guess
    assert best == 0 and share > 0.5
    assert '"opp":0' in player.log.getvalue().splitlines()[-1]
    assert "problem" not in player.log.getvalue()
