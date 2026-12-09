"""Fitting the tuned evaluation: the rows, the model and the file the library reads.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_tune_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from sprint.data import build_positions
from sprint.search import pywrap
from sprint.starter_rules import FowBoard
from sprint.tests.test_search_features import random_game
from sprint.train import tune_eval

NAMES = pywrap.eval_layout()
TEAMS = {"strong": 0, "weak": 1}


def record(seed: int, result: str = "1-0") -> dict:
    return {"id": f"game{seed}", "moves": random_game(seed, plies=50), "result": result,
            "whitePlayerId": "strong", "blackPlayerId": "weak"}


def write_shard(folder: Path, records: list[dict]) -> None:
    games = [build_positions.encode_game(item, TEAMS, 2 * len(NAMES)) for item in records]
    arrays = {key: np.concatenate([game[key] for game in games]) for key in games[0]}
    np.savez_compressed(folder / "pos-00000.npz", features=np.asarray(NAMES), **arrays)


def test_rows_carry_the_result_from_the_movers_side() -> None:
    game = build_positions.encode_game(record(1, "1-0"), TEAMS, 2 * len(NAMES))
    rows = len(game["ply"])
    assert rows == len(record(1)["moves"]) and game["board"].shape == (rows, 64)
    assert game["feat"].shape == (rows, 2 * len(NAMES))
    assert list(game["result"][:4]) == [build_positions.WIN, build_positions.LOSS] * 2
    assert list(game["left"][:2]) == [rows, rows - 1] and set(game["white_team"]) == {0}
    drawn = build_positions.encode_game(record(1, "1/2-1/2"), TEAMS, 2 * len(NAMES))
    assert set(drawn["result"]) == {build_positions.DRAW}
    with pytest.raises(ValueError):
        build_positions.encode_game({**record(1), "moves": ["e2e4", "e2e4"]}, TEAMS, 2 * len(NAMES))


def test_rows_from_games_between_strong_teams_count_more() -> None:
    ratings = torch.tensor([2000.0, 1400.0, 1900.0])
    weights = tune_eval.row_weights(torch.tensor([0, 0, 2, -1]), torch.tensor([2, 1, 2, 0]), ratings, 1700.0)
    assert weights[0] > 0.9 and weights[1] < 0.2 and weights[2] == weights[0]
    assert weights[3] == pytest.approx(0.1 + torch.sigmoid(torch.tensor(-2.0)).item())  # an unknown team is 1500


def test_the_model_and_the_library_agree_on_every_position() -> None:
    torch.manual_seed(3)
    model = tune_eval.EvalModel(len(NAMES))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    flat = model.flat_weights()
    assert len(flat) == pywrap.eval_weight_count()
    moves = random_game(7, plies=60)
    game = build_positions.encode_game({**record(7), "moves": moves}, TEAMS, 2 * len(NAMES))
    with torch.no_grad():
        logits = model(torch.from_numpy(game["board"]), torch.from_numpy(game["feat"]), torch.from_numpy(game["phase"]))
    board = FowBoard()
    for row, uci in enumerate(moves):
        expected = float(logits[row]) * tune_eval.SCORE_PER_LOGIT
        assert abs(pywrap.evaluate(board.fen(), flat) - expected) <= 4.0, (row, board.fen())
        board.push(chess.Move.from_uci(uci))


def test_fit_writes_weights_the_library_accepts_and_learns_who_is_ahead(tmp_path: Path) -> None:
    data = tmp_path / "positions"
    data.mkdir()
    # White wins every game: with White to move the mover wins, with Black to move it loses, so
    # the only thing to learn from these rows is a large bonus for having the move.
    write_shard(data, [record(seed) for seed in range(12)])
    teams = tmp_path / "teams.json"
    teams.write_text(json.dumps(TEAMS))
    board = tmp_path / "leaderboard.json"
    board.write_text(json.dumps({"players": [{"id": "strong", "rating": 2000}, {"id": "weak", "rating": 1800}]}))
    out = tmp_path / "out"
    assert tune_eval.main(["--data", str(data), "--teams", str(teams), "--leaderboard", str(board), "--out", str(out),
                           "--epochs", "30", "--batch", "64", "--lr", "0.05", "--holdout-every", "4",
                           "--device", "cpu"]) == 0
    weights = pywrap.read_eval_weights(out / "eval.json")
    report = json.loads((out / "report.json").read_text())
    assert set(report["val_loss"]) == {"constant", *tune_eval.STAGES}
    assert report["train_loss"] < report["val_loss"]["constant"]
    assert report["weights_cp"]["tempo"][0] > 100
    assert pywrap.evaluate(chess.STARTING_FEN, weights) > 100


def test_dropped_features_leave_the_rows_and_the_file() -> None:
    game = build_positions.encode_game(record(3), TEAMS, 2 * len(NAMES))
    dropped = ["VISION", "CASTLING"]
    feat, names = tune_eval.without_features(game["feat"], NAMES, dropped)
    assert names == [name for name in NAMES if name not in dropped] and feat.shape == (len(game["ply"]), 2 * len(names))
    keep = NAMES.index("SHELTER_NEAR")
    assert (feat[:, names.index("SHELTER_NEAR")] == game["feat"][:, keep]).all()
    assert (feat[:, len(names) + names.index("SHELTER_NEAR")] == game["feat"][:, len(NAMES) + keep]).all()
    with pytest.raises(ValueError):
        tune_eval.without_features(game["feat"], NAMES, ["NO_SUCH_FEATURE"])
