"""The C++ Fog-of-War engine must agree exactly with ``starter/referee.py``.

Run from the repository root (keeps bytecode and pytest caches out of the tree):

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider -rP \
        sprint/tests/test_engine_diff.py

Environment:
    FOW_DIFF_GAMES    seeded random games to compare (default 550; four times as
                      many random set-up positions are compared on top)
    FOW_DIFF_WORKERS  worker processes for them (default min(8, cpu count); 1 = no fork)
    FOW_REPLAY_DIR    directory of raw-*.jsonl.gz arena replays to check (optional)

The harness (referee trace, fow_cli runner, comparison) lives in
sprint/engine/fow_oracle.py and the game generators in sprint/engine/fow_policies.py.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import multiprocessing
import os
import random
import sys
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engine"
sys.path.insert(0, str(ENGINE_DIR))

import fow_oracle as oracle  # noqa: E402
from fow_oracle import chess, referee  # noqa: E402
from fow_policies import POLICIES, play_reference_game  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "replay_68254aiz.json"
DEFAULT_GAMES = 550
GAMES = int(os.environ.get("FOW_DIFF_GAMES", DEFAULT_GAMES))
WORKERS = int(os.environ.get("FOW_DIFF_WORKERS", min(8, os.cpu_count() or 1)))
REPLAY_DIR = os.environ.get("FOW_REPLAY_DIR")
CHUNK_GAMES = 20
REPLAY_BATCH = 50
POSITIONS_PER_GAME = 4  # random set-up positions are short, so run more of them
MAX_TRACKED_KEYS = 3_000_000
START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
CASTLE_FEN = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
KNIGHT_SHUFFLE = ("g1f3", "g8f6", "f3g1", "f6g8")

_hash_to_key: dict[int, int] = {}
_key_to_hash: dict[int, int] = {}


@pytest.fixture(scope="session", autouse=True)
def engine_cli() -> Path:
    return oracle.build_engine()


def agree(moves: Sequence[str] = (), fen: str | None = None, max_plies: int | None = None) -> tuple:
    """Assert engine == referee on every ply of the line; return the (engine) frames."""
    limit = oracle.DEFAULT_MAX_PLIES if max_plies is None else max_plies
    expected = oracle.reference_trace(moves, fen, limit)
    engine = oracle.engine_replay([oracle.replay_line(moves, fen, max_plies)])[0]
    difference = oracle.first_difference(expected, engine)
    assert difference is None, difference
    return engine.frames  # equal to the referee's, plus the engine-only Zobrist key


def at(view: str, square: str) -> str:
    return view[chess.parse_square(square)]


def verdict(frame) -> tuple:
    return frame.result, frame.reason


def rights(frame) -> str:
    return frame.key.split("/")[2]


# --------------------------------------------------------------------------- seeded random games


def _scatter_army(rng: random.Random, board, color: bool, castle_like: bool) -> None:
    order = rng.sample(range(64), 64)

    def put(piece_type: int, wanted: int | None = None) -> None:
        free = wanted is not None and board.piece_type_at(wanted) is None
        square = wanted if free else next(sq for sq in order if board.piece_type_at(sq) is None)
        board.set_piece_at(square, chess.Piece(piece_type, color))

    back = 0 if color else 7
    if rng.random() < 0.92:
        put(chess.KING, chess.square(4, back) if castle_like and rng.random() < 0.85 else None)
    for file in (0, 7):
        if castle_like and rng.random() < 0.7:
            put(chess.ROOK, chess.square(file, back))
    officers = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.BISHOP, chess.KNIGHT, chess.KNIGHT, chess.QUEEN)
    for piece_type in rng.sample(officers, rng.randint(0, 5)):
        put(piece_type)
    for _ in range(rng.choice((0, 1, 2, 4, 8))):
        ranks = range(8) if rng.random() < 0.06 else range(1, 7)  # rarely a pawn on a back rank
        put(chess.PAWN, chess.square(rng.randrange(8), rng.choice(ranks)))


def _blocked_army(rng: random.Random, board, color: bool) -> None:
    """Only pawns with something right in front: usually a side without any move."""
    for file in rng.sample(range(8), rng.randint(0, 3)):
        square = chess.square(file, rng.randrange(1, 6) if color else rng.randrange(2, 7))
        blocker = chess.Piece(rng.choice((chess.PAWN, chess.KNIGHT)), not color)
        board.set_piece_at(square, chess.Piece(chess.PAWN, color))
        board.set_piece_at(square + (8 if color else -8), blocker)


def _en_passant_field(rng: random.Random, board, white_to_move: bool) -> str:
    """Mostly a square behind a pawn that could have just made a double step."""
    roll = rng.random()
    if roll < 0.2:
        return chess.SQUARE_NAMES[chess.square(rng.randrange(8), rng.choice((2, 5)))]  # arbitrary, often nonsense
    if roll > 0.75:
        return "-"
    pushed = chess.square(rng.randrange(8), 4 if white_to_move else 3)
    if board.piece_type_at(pushed) is None and rng.random() < 0.8:
        board.set_piece_at(pushed, chess.Piece(chess.PAWN, not white_to_move))
    for beside in (pushed - 1, pushed + 1):
        same_rank = 0 <= beside < 64 and chess.square_rank(beside) == chess.square_rank(pushed)
        if same_rank and board.piece_type_at(beside) is None and rng.random() < 0.5:
            board.set_piece_at(beside, chess.Piece(chess.PAWN, white_to_move))
    return chess.SQUARE_NAMES[pushed + (8 if white_to_move else -8)]


def _random_fen(rng: random.Random) -> str:
    """An arbitrary (often unreachable) position: stresses rules away from normal play."""
    board = chess.Board(None)
    white_to_move = rng.random() < 0.5
    castle_like = rng.random() < 0.4
    blocked = rng.random() < 0.08
    for color in (chess.WHITE, chess.BLACK):
        if blocked and color == white_to_move:
            _blocked_army(rng, board, color)
        else:
            _scatter_army(rng, board, color, castle_like)
    castling = "".join(flag for flag in "KQkq" if rng.random() < 0.6) or "-"
    en_passant = _en_passant_field(rng, board, white_to_move)
    halfmove = rng.choice((0, 0, 0, 0, 0, 0, 7, 50, 98, 99, 100, 140))
    return f"{board.board_fen()} {'w' if white_to_move else 'b'} {castling} {en_passant} {halfmove} 1"


def _play_random_position(seed: str) -> tuple[str, tuple, Counter]:
    rng = random.Random(seed)
    fen = _random_fen(rng)
    max_plies = rng.choice((3, 8, oracle.DEFAULT_MAX_PLIES))
    game = oracle.ReferenceGame(fen, max_plies)
    frames, moves, stats = [game.frame()], [], Counter()
    for _ in range(rng.randint(0, 10)):
        legal = game.legal_moves()
        if not legal:
            break
        move = rng.choice(legal)
        stats["en_passant"] += game.board.is_en_passant(move)
        stats["castle"] += game.board.is_castling(move)
        game.push(move)
        moves.append(move.uci())
        frames.append(game.frame())
    stats.update(f"reason:{frame.reason}" for frame in frames if frame.reason)
    return oracle.replay_line(moves, fen, max_plies), tuple(frames), stats


def _play_policy_game(name: str, seed: str) -> tuple[str, tuple, Counter]:
    moves, frames, max_plies, stats = play_reference_game(POLICIES[name], seed)
    return oracle.replay_line(moves, max_plies=max_plies), tuple(frames), stats


def _key_digest(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")


def _run_chunk(task: tuple[str, list[int]]) -> dict:
    """Worker: play games on the referee, replay them in the engine, compare."""
    name, indices = task
    play = _play_random_position if name == "positions" else lambda seed: _play_policy_game(name, seed)
    seeds = [f"{name}:{index}" for index in indices]
    played = [play(seed) for seed in seeds]
    engine_games = oracle.engine_replay([line for line, _, _ in played])
    failures, pairs, stats, plies = [], set(), Counter(), 0
    for seed, (line, frames, game_stats), engine in zip(seeds, played, engine_games):
        difference = oracle.first_difference(frames, engine)
        if difference:
            failures.append(f"game {seed}: {difference}\n  replay line: {line}")
        stats += game_stats
        plies += len(frames)
        pairs.update((int(frame.key_hash, 16), _key_digest(frame.key)) for frame in engine.frames)
    return {"failures": failures, "pairs": sorted(pairs), "stats": stats, "plies": plies}


def _map_chunks(tasks: list) -> list[dict]:
    if WORKERS <= 1 or len(tasks) <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [_run_chunk(task) for task in tasks]
    with multiprocessing.get_context("fork").Pool(min(WORKERS, len(tasks))) as pool:
        return pool.map(_run_chunk, tasks, chunksize=1)


def _zobrist_problem(pairs: list[tuple[int, int]]) -> str | None:
    """The 64-bit key must be a function of the exact key, and an injective one."""
    for key_hash, digest in pairs:
        if _hash_to_key.get(key_hash, digest) != digest:
            return f"hash {key_hash:016x} stands for two different positions"
        if _key_to_hash.get(digest, key_hash) != key_hash:
            return f"one position hashed to both {key_hash:016x} and {_key_to_hash[digest]:016x}"
        if len(_hash_to_key) < MAX_TRACKED_KEYS:
            _hash_to_key[key_hash] = digest
            _key_to_hash[digest] = key_hash
    return None


def _compare_games(name: str, count: int) -> Counter:
    tasks = [(name, list(range(first, min(first + CHUNK_GAMES, count)))) for first in range(0, count, CHUNK_GAMES)]
    results = _map_chunks(tasks)
    failures = [failure for result in results for failure in result["failures"]]
    stats = sum((result["stats"] for result in results), Counter())
    plies = sum(result["plies"] for result in results)
    print(f"{name}: {count} games, {plies} positions compared, {dict(sorted(stats.items()))}")
    assert not failures, f"{len(failures)} of {count} games differ; first:\n{failures[0]}"
    for result in results:
        problem = _zobrist_problem(result["pairs"])
        assert problem is None, problem
    return stats


@pytest.mark.parametrize("name", list(POLICIES))
def test_seeded_random_games_match_referee(name: str) -> None:
    policy = POLICIES[name]
    count = max(1, round(GAMES * policy.share / sum(p.share for p in POLICIES.values())))
    stats = _compare_games(name, count)
    if GAMES >= DEFAULT_GAMES:  # the policy must actually reach the rules it exists for
        missing = [stat for stat in policy.expect if not stats[stat]]
        assert not missing, f"policy {name} never produced {missing} in {count} games"


def test_random_setup_positions_match_referee() -> None:
    stats = _compare_games("positions", POSITIONS_PER_GAME * GAMES)
    if GAMES >= DEFAULT_GAMES:
        wanted = ("en_passant", "castle", "reason:No legal moves", "reason:50-move rule", "reason:King capturable")
        assert not [stat for stat in wanted if not stats[stat]], stats


# --------------------------------------------------------------------------- targeted rules


@pytest.mark.parametrize(
    "fen",
    [
        "4kr2/8/8/8/8/8/8/R3K2R w KQ - 0 1",  # f1 attacked: castling through an attack
        "4k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1",  # g1 attacked: castling into an attack
        "4k3/4r3/8/8/8/8/8/R3K2R w KQ - 0 1",  # e1 attacked: castling out of an attack
        "2rrk3/8/8/8/8/8/8/R3K2R w KQ - 0 1",  # c1 and d1 attacked
    ],
)
def test_castling_ignores_attacked_squares(fen: str) -> None:
    assert {"e1g1", "e1c1"} <= set(agree(fen=fen)[0].moves)


@pytest.mark.parametrize(
    ("move", "king", "rook", "vacated"),
    [("e1g1", "g1", "f1", "h1"), ("e1c1", "c1", "d1", "a1"), ("e8g8", "g8", "f8", "h8"), ("e8c8", "c8", "d8", "a8")],
)
def test_castling_moves_king_and_rook(move: str, king: str, rook: str, vacated: str) -> None:
    white = move[1] == "1"
    frames = agree([move] if white else ["a1b1", move], fen=CASTLE_FEN)
    board = frames[-1].board
    assert at(board, king).lower() == "k" and at(board, rook).lower() == "r"
    assert at(board, vacated) == "-" and at(board, move[:2]) == "-"
    assert rights(frames[-1]) == ("kq" if white else "K")
    assert frames[-1].halfmove == len(frames) - 1  # castling is not a zeroing move


def test_castling_into_an_attack_loses_at_once() -> None:
    frames = agree(["e1g1"], fen="4k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1")
    assert verdict(frames[1]) == ("0-1", "King capturable")


def test_castling_needs_every_square_between_king_and_rook_empty() -> None:
    moves = agree(fen="r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1")[0].moves
    assert "e1g1" in moves and "e1c1" not in moves  # b1 blocks although the king never crosses it


def test_castling_rights_are_lost_when_the_king_moves() -> None:
    frames = agree("e1e2 e8e7 e2e1 e7e8".split(), fen=CASTLE_FEN)
    assert [rights(frame) for frame in frames] == ["KQkq", "kq", "-", "-", "-"]
    assert frames[4].board == frames[0].board and frames[4].key_hash != frames[0].key_hash
    assert not {"e1g1", "e1c1"} & set(frames[4].moves)


def test_castling_rights_are_lost_when_the_rook_moves() -> None:
    frames = agree("a1a2 h8h7 a2a1 h7h8".split(), fen=CASTLE_FEN)
    assert [rights(frame) for frame in frames] == ["KQkq", "Kkq", "Kq", "Kq", "Kq"]
    assert "e1g1" in frames[4].moves and "e1c1" not in frames[4].moves


def test_castling_right_stays_lost_after_the_rook_is_captured_and_replaced() -> None:
    fen = "r3k2r/8/8/8/8/8/R5b1/R3K2R b KQkq - 0 1"
    frames = agree("g2h1 a2h2 h1d5 h2h1 d5c6".split(), fen=fen)
    assert rights(frames[1]) == "Qkq"
    assert at(frames[5].board, "h1") == "R" and at(frames[5].board, "e1") == "K"
    assert "e1g1" not in frames[5].moves and "e1c1" in frames[5].moves


def test_en_passant_is_seen_by_the_capturing_side_for_one_ply_only() -> None:
    frames = agree("e2e4 a7a6 e4e5 d7d5 a2a3 a6a5".split())
    offered, declined = frames[4], frames[5]
    assert "e5d6" in offered.moves and offered.key.endswith("/d6")
    assert at(offered.white, "d6") == "-" and at(offered.white, "d5") == "p"
    assert at(declined.white, "d6") == "?" and at(declined.white, "d5") == "?"
    assert "e5d6" not in frames[6].moves


def test_en_passant_capture_removes_the_pawn() -> None:
    frames = agree("e2e4 a7a6 e4e5 d7d5 e5d6".split())
    assert at(frames[5].board, "d6") == "P" and at(frames[5].board, "d5") == "-"
    assert frames[5].halfmove == 0


def test_en_passant_square_is_ignored_for_the_side_not_to_move() -> None:
    fen = "4k3/8/8/3pP3/8/8/8/4K3 {} - d6 0 1"
    mover = agree(fen=fen.format("w"))[0]
    assert "e5d6" in mover.moves and at(mover.white, "d6") == "-" and at(mover.white, "d5") == "p"
    waiting = agree(fen=fen.format("b"))[0]
    assert at(waiting.white, "d6") == "?" and at(waiting.white, "d5") == "?"
    assert waiting.key.endswith("/-")


def test_blocked_pawn_does_not_see_its_blocker() -> None:
    frame = agree(fen="4k3/8/8/4p3/4P3/8/8/4K3 w - - 0 1")[0]
    assert "e4e5" not in frame.moves
    assert [at(frame.white, sq) for sq in ("d5", "e5", "f5")] == ["?", "?", "?"]
    assert [at(frame.black, sq) for sq in ("d4", "e4", "f4")] == ["?", "?", "?"]


def test_double_push_sees_only_the_squares_it_can_reach() -> None:
    far = agree(fen="4k3/8/8/8/4n3/8/4P3/K7 w - - 0 1")[0]
    assert at(far.white, "e3") == "-" and at(far.white, "e4") == "?"
    near = agree(fen="4k3/8/8/8/8/4n3/4P3/K7 w - - 0 1")[0]
    assert at(near.white, "e3") == "?" and at(near.white, "e4") == "?"


def test_pawn_sees_a_diagonal_square_only_when_it_can_capture() -> None:
    frame = agree(fen="4k3/8/8/3np3/4P3/8/8/4K3 w - - 0 1")[0]
    assert "e4d5" in frame.moves and "e4f5" not in frame.moves
    assert [at(frame.white, sq) for sq in ("d5", "e5", "f5")] == ["n", "?", "?"]


def test_side_without_any_move_loses() -> None:
    white = agree(fen="KBBBBBBB/PPPPPPPP/8/8/8/8/8/7k w - - 0 1")[0]
    assert white.moves == () and verdict(white) == ("0-1", "No legal moves")
    black = agree(fen="7K/8/8/8/8/8/pppppppp/kbbbbbbb b - - 0 1")[0]
    assert black.moves == () and verdict(black) == ("1-0", "No legal moves")


def test_outcome_checks_run_in_referee_order() -> None:
    no_king = agree(fen="KBBBBBBB/PPPPPPPP/8/8/8/8/8/8 w - - 100 1")[0]
    assert verdict(no_king) == ("1-0", "King capturable")  # before 50-move and no-moves
    attacked = agree(fen="7k/8/8/8/8/8/8/4K2R w - - 100 80")[0]
    assert verdict(attacked) == ("1-0", "King capturable")
    stuck = agree(fen="KBBBBBBB/PPPPPPPP/8/8/8/8/8/7k w - - 100 1")[0]
    assert verdict(stuck) == ("1/2-1/2", "50-move rule")  # before no-moves
    fen = START_FEN.replace(" 0 1", " 92 1")
    frames = agree(KNIGHT_SHUFFLE * 2, fen=fen, max_plies=8)
    assert frames[8].halfmove == 100 and frames[8].repetitions == 3
    assert verdict(frames[8]) == ("1/2-1/2", "Threefold repetition")  # before 50-move and move limit
    hanging = agree(("a1a2", "b8a6", "a2a1", "a6b8") * 2, fen="1n5k/8/8/8/8/8/8/R3K2R w - - 0 1")
    assert hanging[8].repetitions == 3
    assert verdict(hanging[8]) == ("1-0", "King capturable")  # before threefold


def test_kings_may_capture_each_other() -> None:
    frames = agree(["e5d5"], fen="8/8/8/3kK3/8/8/8/8 w - - 0 1")
    assert verdict(frames[0]) == ("1-0", "King capturable")
    assert frames[1].board.count("k") == 0 and verdict(frames[1]) == ("1-0", "No legal moves")


def test_king_takes_king_keeps_the_dead_kings_castling_rights() -> None:
    """python-chess quirk (if/elif in Board.push); it only shows in the repetition key."""
    by_king = agree(["f7e8", "a8a7"], fen="r3k2r/5K2/8/8/8/8/8/8 w kq - 0 1")
    assert [rights(frame) for frame in by_king] == ["kq", "kq", "k"]
    assert not {"e8g8", "e8c8"} & set(by_king[1].moves)
    by_rook = agree(["e1e8"], fen="r3k2r/8/8/8/8/8/8/4RK2 w kq - 0 1")
    assert [rights(frame) for frame in by_rook] == ["kq", "-"]


def test_threefold_repetition_counts_the_initial_position() -> None:
    frames = agree(KNIGHT_SHUFFLE * 2)
    assert [frame.repetitions for frame in frames[::4]] == [1, 2, 3]
    assert frames[7].reason is None and verdict(frames[8]) == ("1/2-1/2", "Threefold repetition")


def test_uncapturable_en_passant_square_does_not_split_repetitions() -> None:
    frames = agree(["e2e4", *("g8f6", "g1f3", "f6g8", "f3g1") * 2])
    assert frames[1].key.endswith("/-")  # ep square e3 is set, but no black pawn can take
    assert [frames[ply].repetitions for ply in (1, 5, 9)] == [1, 2, 3]
    assert frames[1].key_hash == frames[5].key_hash == frames[9].key_hash
    assert frames[8].reason is None and frames[9].reason == "Threefold repetition"


def test_capturable_en_passant_square_is_a_distinct_position() -> None:
    opening = ["e2e4", "a7a6", "e4e5", "d7d5"]
    frames = agree([*opening, *KNIGHT_SHUFFLE * 3])
    assert frames[4].key.endswith("/d6")
    assert [frames[4 + 4 * cycle].repetitions for cycle in range(4)] == [1, 1, 2, 3]
    assert frames[4].key_hash != frames[8].key_hash == frames[12].key_hash
    assert frames[12].reason is None and frames[16].reason == "Threefold repetition"


def test_fifty_move_rule_triggers_at_100_halfmoves() -> None:
    fen = "4k3/8/8/8/8/8/P7/4K2R w - - 99 80"
    quiet = agree(["h1h2"], fen=fen)
    assert quiet[0].reason is None and quiet[1].halfmove == 100
    assert verdict(quiet[1]) == ("1/2-1/2", "50-move rule")
    pawn = agree(["a2a3"], fen=fen)
    assert pawn[1].halfmove == 0 and pawn[1].reason is None
    capture = agree(["h1h8"], fen="4k2r/8/8/8/8/8/8/4K2R w - - 99 80")
    assert capture[1].halfmove == 0 and capture[1].reason is None


def test_move_limit_is_a_draw_after_the_rules_are_checked() -> None:
    frames = agree(["e2e4", "e7e5"], max_plies=2)
    assert frames[1].reason is None and verdict(frames[2]) == oracle.MOVE_LIMIT


@pytest.mark.parametrize("piece", "qrbn")
def test_promotion_with_and_without_capture(piece: str) -> None:
    fen = "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1"
    for move in (f"a7a8{piece}", f"a7b8{piece}"):
        frames = agree([move], fen=fen)
        assert move in frames[0].moves and "a7a8" not in frames[0].moves
        assert at(frames[1].board, move[2:4]) == piece.upper() and at(frames[1].board, "a7") == "-"


@pytest.mark.parametrize(
    ("fen", "move"),
    [
        (START_FEN, "e2e5"),  # not a pawn move
        (START_FEN, "e7e5"),  # the other side's piece
        (START_FEN, "e2e4q"),  # promotion suffix on a normal move
        (START_FEN, "e1g1"),  # castling through own pieces
        ("r3k2r/8/8/8/8/8/8/R3K2R w kq - 0 1", "e1g1"),  # no castling right
        ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8"),  # promotion piece missing
    ],
)
def test_replay_rejects_moves_the_referee_rejects(fen: str, move: str) -> None:
    assert chess.Move.from_uci(move) not in referee.fow_moves(referee.FowBoard(fen))
    assert oracle.engine_replay([oracle.replay_line([move], fen)])[0].status.startswith("illegal")


# --------------------------------------------------------------------------- recorded arena replays


def _replay_problem(replay: dict, engine: oracle.EngineGame) -> str | None:
    frames = replay["frames"]
    label = f"replay {replay.get('id')}"
    if engine.status != "ok" or len(engine.frames) != len(frames):
        return f"{label}: engine status {engine.status!r}, {len(engine.frames)} of {len(frames)} frames"
    for recorded, got in zip(frames, engine.frames):
        for name in ("ply", "board", "white", "black"):
            if recorded[name] != getattr(got, name):
                return f"{label} ply {recorded['ply']}: {name} {getattr(got, name)!r} != recorded {recorded[name]!r}"
    early = next((frame for frame in engine.frames[:-1] if frame.reason), None)
    if early:
        return f"{label}: engine ends the game at ply {early.ply} ({early.reason}) but the arena played on"
    final = verdict(engine.frames[-1])
    if replay["reason"] in oracle.RULE_REASONS and final != (replay["result"], replay["reason"]):
        return f"{label}: engine verdict {final}, arena {(replay['result'], replay['reason'])}"
    return None


def _replay_problems(replays: Sequence[dict]) -> list[str]:
    lines = []
    for replay in replays:
        moves = [frame["move"] for frame in replay["frames"][1:]]
        limit = len(moves) if replay["reason"] == oracle.MOVE_LIMIT[1] else None
        lines.append(oracle.replay_line(moves, max_plies=limit))
    problems = (_replay_problem(replay, engine) for replay, engine in zip(replays, oracle.engine_replay(lines)))
    return [problem for problem in problems if problem]


def _shard_replays(path: Path) -> Iterator[dict]:
    """Records of one shard; a damaged tail (interrupted download) ends it quietly."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    return
                yield json.loads(line)
    except (EOFError, zlib.error, gzip.BadGzipFile, json.JSONDecodeError):
        return


def test_arena_replay_fixture_is_reproduced() -> None:
    replay = json.loads(FIXTURE.read_text())
    assert replay["reason"] in oracle.RULE_REASONS and len(replay["frames"]) == 94
    assert _replay_problems([replay]) == []


def test_referee_harness_reproduces_the_arena_fixture() -> None:
    """Guards the oracle itself: the local starter rules are the arena's rules."""
    replay = json.loads(FIXTURE.read_text())
    frames = oracle.reference_trace([frame["move"] for frame in replay["frames"][1:]])
    recorded = [(frame["ply"], frame["board"], frame["white"], frame["black"]) for frame in replay["frames"]]
    assert [(frame.ply, frame.board, frame.white, frame.black) for frame in frames] == recorded
    assert verdict(frames[-1]) == (replay["result"], replay["reason"])


@pytest.mark.skipif(not REPLAY_DIR, reason="FOW_REPLAY_DIR is not set")
def test_archived_arena_replays_are_reproduced() -> None:
    paths = sorted(Path(REPLAY_DIR).glob("raw-*.jsonl.gz"))
    assert paths, f"no raw-*.jsonl.gz files in {REPLAY_DIR}"
    games = plies = 0
    reasons: Counter = Counter()
    problems: list[str] = []
    batch: list[dict] = []
    for replay in (replay for path in paths for replay in _shard_replays(path)):
        batch.append(replay)
        games, plies = games + 1, plies + len(replay["frames"])
        reasons[replay["reason"] if replay["reason"] in oracle.RULE_REASONS else "other (not a rules verdict)"] += 1
        if len(batch) >= REPLAY_BATCH:
            problems += _replay_problems(batch)
            batch = []
    problems += _replay_problems(batch) if batch else []
    print(f"archived replays: {games} games, {plies} frames from {len(paths)} shards, {dict(reasons)}")
    assert games > 0, "the shards contain no readable replay"
    assert not problems, f"{len(problems)} replays differ; first: {problems[0]}"


# --------------------------------------------------------------------------- engine self-checks


def _reference_perft(board, depth: int) -> int:
    if depth == 0:
        return 1
    nodes = 0
    for move in referee.fow_moves(board):
        board.push(move)
        nodes += _reference_perft(board, depth - 1)
        board.pop()
    return nodes


@pytest.mark.parametrize(
    ("fen", "depth"),
    [
        (START_FEN, 3),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 3),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 2),
        ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),
    ],
)
def test_perft_matches_referee_move_tree(fen: str, depth: int) -> None:
    expected = _reference_perft(referee.FowBoard(fen), depth)
    columns = oracle.run_cli(["perft", str(depth), *fen.split()]).split()
    assert columns[0] == "perft" and int(columns[2]) == expected


def test_engine_internal_consistency_checks_pass() -> None:
    assert oracle.run_cli(["selftest"]).strip().endswith("selftest ok")


def test_bench_reports_both_rates() -> None:
    report = dict(line.split("\t")[:2] for line in oracle.run_cli(["bench", "0.05"]).splitlines())
    assert float(report["playout_plies_per_sec"]) > 0 and float(report["perft_nodes_per_sec"]) > 0
