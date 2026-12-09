"""The dataset builder must reproduce the arena's own frames and encode them faithfully."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import chess
import numpy as np
import pytest

from sprint.data import features as F
from sprint.data.build_dataset import build_all, encode_game, game_index_for, replay_frames
from sprint.data.replay_store import compact_record
from sprint.tests.reference_features import reference_inputs

from sprint.starter_rules import FowBoard, ObservationTracker, fow_moves

FIXTURE = Path(__file__).parent / "fixtures" / "replay_68254aiz.json"
GAMES = Path(__file__).parent / "fixtures" / "games_small.jsonl"
INPUT_FIELDS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply")
TEAMS = {"4c181de5ace742458d7a6f91d657e912": 3, "strongly-invisible": 7}


@pytest.fixture(scope="module")
def raw() -> dict:
    return json.loads(FIXTURE.read_text())


@pytest.fixture(scope="module")
def record(raw: dict) -> dict:
    return compact_record(raw)


@pytest.fixture(scope="module")
def encoded(record: dict) -> dict[str, np.ndarray]:
    return encode_game(record, game_index=5, teams=TEAMS)


def test_regenerated_frames_match_the_arena_replay_exactly(raw: dict, record: dict) -> None:
    frames = list(replay_frames(record["moves"]))
    assert len(frames) == len(raw["frames"])
    for mine, theirs in zip(frames, raw["frames"]):
        assert mine.board == theirs["board"]
        assert mine.white == theirs["white"]
        assert mine.black == theirs["black"]


def test_one_sample_per_decision_with_metadata(record: dict, encoded: dict[str, np.ndarray]) -> None:
    n = record["plies"]
    assert len(encoded["ply"]) == n
    assert encoded["ply"].tolist() == list(range(n))
    assert encoded["color"].tolist() == [1 - (ply % 2) for ply in range(n)]  # 1 = white to move
    assert set(encoded["game"].tolist()) == {5}
    white_rows = encoded["color"] == 1
    assert set(encoded["team"][white_rows].tolist()) == {3}
    assert set(encoded["opp"][white_rows].tolist()) == {7}
    assert set(encoded["version"][white_rows].tolist()) == {32}
    assert set(encoded["opp_version"][white_rows].tolist()) == {42}


def test_result_is_from_the_movers_point_of_view(encoded: dict[str, np.ndarray]) -> None:
    # The fixture is a 0-1 game.
    assert set(encoded["result"][encoded["color"] == 1].tolist()) == {F.RESULT_LOSS}
    assert set(encoded["result"][encoded["color"] == 0].tolist()) == {F.RESULT_WIN}


def test_canonical_orientation_puts_the_mover_at_the_bottom(encoded: dict[str, np.ndarray]) -> None:
    for row in (0, 1):  # first white decision, first black decision
        board = encoded["board"][row]
        assert board[chess.E1] == F.BOARD_OWN + chess.KING - 1
        assert board[chess.E8] == F.BOARD_ENEMY + chess.KING - 1
        assert all(board[sq] == F.BOARD_OWN + chess.PAWN - 1 for sq in range(8, 16))
        current = encoded["obs"][row, -1]
        assert current[chess.E1] == F.OBS_OWN + chess.KING - 1
        assert all(current[sq] == F.OBS_UNKNOWN for sq in range(32, 64))


def test_observation_never_contradicts_the_true_board(encoded: dict[str, np.ndarray]) -> None:
    current = encoded["obs"][:, -1]
    board = encoded["board"]
    seen = current != F.OBS_UNKNOWN
    expected = np.where(
        board == 0,
        F.OBS_EMPTY,
        np.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + F.OBS_ENEMY, board - F.BOARD_OWN + F.OBS_OWN),
    )
    assert np.array_equal(current[seen], expected[seen])
    own = (board >= F.BOARD_OWN) & (board < F.BOARD_ENEMY)
    assert seen[own].all()  # a player always sees its own pieces


def test_history_is_padded_before_the_game_started(encoded: dict[str, np.ndarray]) -> None:
    assert (encoded["obs"][0, :-1] == F.OBS_PAD).all()
    assert (encoded["obs"][0, -1] != F.OBS_PAD).all()
    assert (encoded["obs"][20] != F.OBS_PAD).all()
    # Consecutive rows shift the window by one ply (each player sees every ply).
    assert np.array_equal(encoded["obs"][21, :-1] == F.OBS_PAD, np.zeros((F.HISTORY - 1, 64), bool))


def test_played_move_is_encoded_in_canonical_squares(record: dict, encoded: dict[str, np.ndarray]) -> None:
    for ply, uci in enumerate(record["moves"]):
        move = chess.Move.from_uci(uci)
        flip = 0 if ply % 2 == 0 else 56
        assert encoded["move_from"][ply] == move.from_square ^ flip
        assert encoded["move_to"][ply] == move.to_square ^ flip
        assert encoded["promo"][ply] == F.PROMO_CODES[move.promotion]
        current = encoded["obs"][ply, -1]
        assert F.OBS_OWN <= current[encoded["move_from"][ply]] < F.OBS_ENEMY
        assert current[encoded["move_to"][ply]] != F.OBS_UNKNOWN


def test_legal_moves_equal_the_observation_only_tracker(raw: dict, record: dict, encoded: dict[str, np.ndarray]) -> None:
    trackers = {chess.WHITE: ObservationTracker(chess.WHITE), chess.BLACK: ObservationTracker(chess.BLACK)}
    ptr = encoded["legal_ptr"]
    for ply, frame in enumerate(raw["frames"][:-1]):
        for color, tracker in trackers.items():
            tracker.observe(frame["white" if color else "black"])
        mover = ply % 2 == 0
        flip = 0 if mover else 56
        expected = {(m.from_square ^ flip) * 64 + (m.to_square ^ flip) for m in trackers[mover].legal_moves()}
        got = set(encoded["legal_flat"][ptr[ply]:ptr[ply + 1]].tolist())
        assert got == expected, f"ply {ply}"
        played = int(encoded["move_from"][ply]) * 64 + int(encoded["move_to"][ply])
        assert played in got
        trackers[mover].record_move(chess.Move.from_uci(record["moves"][ply]))


def test_memory_planes_remember_and_forget(encoded: dict[str, np.ndarray]) -> None:
    current = encoded["obs"][:, -1]
    visible_enemy = (current >= F.OBS_ENEMY) & (current < F.OBS_PAD)
    # Whatever is visible now is remembered with age zero.
    assert np.array_equal(encoded["seen_type"][visible_enemy], current[visible_enemy] - F.OBS_ENEMY + 1)
    assert (encoded["seen_age"][visible_enemy] == 0).all()
    # A square seen empty or holding an own piece carries no enemy memory.
    cleared = (current == F.OBS_EMPTY) | ((current >= F.OBS_OWN) & (current < F.OBS_ENEMY))
    assert (encoded["seen_type"][cleared] == 0).all()
    # Memory exists for squares that are fogged now (otherwise the plane is pointless).
    fogged_memory = (current == F.OBS_UNKNOWN) & (encoded["seen_type"] > 0)
    assert fogged_memory.any()
    assert (encoded["seen_age"][fogged_memory] > 0).all()
    assert (encoded["unseen_age"][current != F.OBS_UNKNOWN] == 0).all()
    assert (encoded["unseen_age"][current == F.OBS_UNKNOWN] > 0).all()


def test_lost_piece_plane_marks_where_the_opponent_just_captured(raw: dict, encoded: dict[str, np.ndarray]) -> None:
    marked = 0
    frames = raw["frames"]
    for ply in range(1, len(frames) - 1):
        mover_white = ply % 2 == 0
        own = "PNBRQK" if mover_white else "pnbrqk"
        before, after = frames[ply - 1]["board"], frames[ply]["board"]
        lost = {sq for sq in range(64) if before[sq] in own and after[sq] not in own}
        flip = 0 if mover_white else 56
        got = set(np.flatnonzero(encoded["lost_now"][ply]).tolist())
        assert got == {sq ^ flip for sq in lost}, f"ply {ply}"
        marked += len(lost)
    assert marked > 0  # the fixture does contain captures


def test_in_check_and_losing_move_labels_follow_the_rules(raw: dict, encoded: dict[str, np.ndarray]) -> None:
    last = len(raw["frames"]) - 2
    assert raw["reason"] == "King capturable"
    assert encoded["move_loses"][last]
    assert not encoded["move_loses"][:last].any()
    board = chess.Board(None)
    for ply, frame in enumerate(raw["frames"][:-1]):
        board.clear()
        for sq, char in enumerate(frame["board"]):
            if char != "-":
                board.set_piece_at(sq, chess.Piece.from_symbol(char))
        mover = ply % 2 == 0
        assert bool(encoded["in_check"][ply]) == board.is_attacked_by(not mover, board.king(mover))


def test_clock_use_matches_the_replay_clocks(raw: dict, encoded: dict[str, np.ndarray]) -> None:
    frames = raw["frames"]
    for ply in (0, 1, 10, 41):
        side = 0 if ply % 2 == 0 else 1
        used = frames[ply]["clocks"][side] + 2.0 - frames[ply + 1]["clocks"][side]
        assert encoded["used"][ply] == pytest.approx(used, abs=1e-4)
        assert encoded["clock"][ply] == pytest.approx(frames[ply]["clocks"][side], abs=1e-4)


def test_corrupt_move_list_is_rejected(record: dict) -> None:
    broken = {**record, "moves": record["moves"][:10] + ["a1a8"] + record["moves"][11:]}
    with pytest.raises(ValueError):
        encode_game(broken, game_index=0, teams=TEAMS)
    wrong_board = {**record, "finalBoard": record["finalBoard"][::-1]}
    with pytest.raises(ValueError):
        encode_game(wrong_board, game_index=0, teams=TEAMS)


@pytest.fixture(scope="module")
def games() -> list[dict]:
    """Nine real games chosen to cover en passant, both castlings, every promotion and every result."""
    return [json.loads(line) for line in GAMES.read_text().splitlines()]


def test_fixture_games_cover_the_special_rules(games: list[dict]) -> None:
    encoded = [encode_game(rec, game_index=0, teams={}) for rec in games]
    assert {int(code) for enc in encoded for code in enc["promo"]} == {0, 1, 2, 3, 4}
    assert {rec["result"] for rec in games} == {"1-0", "0-1", "1/2-1/2"}
    assert any(enc["captured"][:, 0].max() > 0 for enc in encoded)
    assert any((enc["rights"] == 0).any() and (enc["rights"] == 3).any() for enc in encoded)


def test_inputs_equal_an_observation_only_reference(games: list[dict], record: dict) -> None:
    for rec in [record, *games]:
        encoded = encode_game(rec, game_index=0, teams={})
        reference = reference_inputs(rec)
        assert len(reference) == len(encoded["ply"])
        for ply, row in enumerate(reference):
            for name in INPUT_FIELDS:
                assert np.array_equal(np.asarray(encoded[name][ply]), np.asarray(row[name])), (rec["id"], ply, name)
            assert encoded["clock"][ply] == pytest.approx(row["clock"], abs=1e-3)


def test_result_labels_for_every_outcome(games: list[dict]) -> None:
    white_label = {"1-0": F.RESULT_WIN, "0-1": F.RESULT_LOSS, "1/2-1/2": F.RESULT_DRAW}
    for rec in games:
        encoded = encode_game(rec, game_index=0, teams={})
        white = encoded["color"] == 1
        assert set(encoded["result"][white].tolist()) == {white_label[rec["result"]]}
        assert set(encoded["result"][~white].tolist()) == {2 - white_label[rec["result"]]}


def test_game_index_is_a_stable_hash_of_the_replay_id() -> None:
    first = game_index_for("68254aiz")
    assert first == game_index_for("68254aiz")
    assert 0 <= first < 2**31
    assert len({game_index_for(f"{n:08x}") for n in range(5000)}) > 4990


def _write_replay_shard(path: Path, records: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")


def _archive(tmp_path: Path, games: list[dict]) -> Path:
    replays = tmp_path / "replays"
    replays.mkdir()
    _write_replay_shard(replays / "compact-00000.jsonl.gz", games[0:4])
    _write_replay_shard(replays / "compact-00001.jsonl.gz", games[3:7])  # games[3] is a duplicate
    _write_replay_shard(replays / "compact-00002.jsonl.gz", games[7:9])  # newest shard: still open
    (replays / "index.jsonl").write_text("".join(json.dumps(rec) + "\n" for rec in games))
    return replays


def test_build_all_skips_duplicates_and_the_open_shard(tmp_path: Path, games: list[dict]) -> None:
    replays, out = _archive(tmp_path, games), tmp_path / "dataset"
    totals = build_all(replays, out, workers=1)
    assert totals["games"] == 7 and totals["errors"] == 0

    shards = sorted(out.glob("ds-*.npz"))
    assert [path.name for path in shards] == ["ds-00000.npz", "ds-00001.npz"]
    ids: list[str] = []
    for path in shards:
        with np.load(path) as shard:
            assert int(shard["feature_version"]) == F.FEATURE_VERSION
            ids += shard["g_id"].tolist()
            per_game = dict(zip(shard["g_id"].tolist(), shard["g_plies"].tolist()))
            for game_id, plies in per_game.items():
                assert int((shard["game"] == game_index_for(game_id)).sum()) == plies
    assert sorted(ids) == sorted(rec["id"] for rec in games[:7])  # each game exactly once

    assert build_all(replays, out, workers=1)["games"] == 0  # nothing left to do
    assert build_all(replays, out, workers=1, include_open=True)["games"] == 2


def test_build_all_rebuilds_shards_from_an_older_encoding(tmp_path: Path, games: list[dict]) -> None:
    replays, out = _archive(tmp_path, games), tmp_path / "dataset"
    build_all(replays, out, workers=1)
    stale = out / "ds-00000.npz"
    with np.load(stale) as shard:
        arrays = {name: shard[name] for name in shard.files}
    arrays["feature_version"] = np.asarray(F.FEATURE_VERSION - 1)
    np.savez_compressed(stale, **arrays)

    assert build_all(replays, out, workers=1)["games"] == 4
    with np.load(stale) as shard:
        assert int(shard["feature_version"]) == F.FEATURE_VERSION


def test_zero_increment_is_not_replaced_by_the_default(record: dict) -> None:
    blitz = {**record, "tc": [180.0, 0.0]}
    encoded = encode_game(blitz, game_index=0, teams=TEAMS)
    assert encoded["used"][0] == pytest.approx(record["clocks"][0][0] - record["clocks"][1][0], abs=1e-4)


def test_danger_label_marks_every_square_the_enemy_attacks(raw: dict, encoded: dict[str, np.ndarray]) -> None:
    board = chess.Board(None)
    for ply, frame in enumerate(raw["frames"][:-1]):
        board.clear()
        for square, char in enumerate(frame["board"]):
            if char != "-":
                board.set_piece_at(square, chess.Piece.from_symbol(char))
        mover = ply % 2 == 0
        flip = 0 if mover else 56
        expected = {square ^ flip for square in range(64) if board.is_attacked_by(not mover, square)}
        assert set(np.flatnonzero(encoded["danger"][ply]).tolist()) == expected, ply
        king = board.king(mover) ^ flip
        assert bool(encoded["danger"][ply, king]) == bool(encoded["in_check"][ply])


def test_every_legal_move_is_labelled_with_whether_it_loses_at_once(record: dict, encoded: dict[str, np.ndarray]) -> None:
    pointers = encoded["legal_ptr"].astype(int)
    assert len(encoded["legal_loses"]) == len(encoded["legal_flat"])
    board = FowBoard()
    for ply, uci in enumerate(record["moves"]):
        mover = board.turn
        expected: dict[int, bool] = {}
        for move in fow_moves(board):
            after = board.copy(stack=False)
            after.push(move)
            king = after.king(mover)
            index = F.policy_index(move.from_square, move.to_square, mover)
            expected[index] = king is None or after.is_attacked_by(not mover, king)
        indices = encoded["legal_flat"][pointers[ply]:pointers[ply + 1]].tolist()
        labels = encoded["legal_loses"][pointers[ply]:pointers[ply + 1]].tolist()
        assert dict(zip(indices, labels)) == expected
        played = int(encoded["move_from"][ply]) * 64 + int(encoded["move_to"][ply])
        assert expected[played] == bool(encoded["move_loses"][ply])
        board.push(chess.Move.from_uci(uci))
    assert encoded["legal_loses"].any() and not encoded["legal_loses"].all()


def test_every_legal_move_is_labelled_with_what_the_reply_can_win(record: dict, encoded: dict[str, np.ndarray]) -> None:
    from sprint.search import pywrap

    pointers = encoded["legal_ptr"].astype(int)
    assert len(encoded["legal_hang"]) == len(encoded["legal_flat"]) and encoded["legal_hang"].dtype == np.uint8
    board = FowBoard()
    for ply, uci in enumerate(record["moves"]):
        mover = board.turn
        expected: dict[int, int] = {}
        for move in fow_moves(board):
            if move.promotion not in (None, chess.QUEEN):
                continue
            after = board.copy(stack=False)
            after.push(move)
            index = F.policy_index(move.from_square, move.to_square, mover)
            expected[index] = min(255, round(pywrap.capture_gain(after.fen()) / F.HANG_STEP))
        indices = encoded["legal_flat"][pointers[ply]:pointers[ply + 1]].tolist()
        labels = encoded["legal_hang"][pointers[ply]:pointers[ply + 1]].tolist()
        assert dict(zip(indices, labels)) == expected, ply
        board.push(chess.Move.from_uci(uci))
    assert (encoded["legal_hang"] > 0).any() and (encoded["legal_hang"] == 0).any()
