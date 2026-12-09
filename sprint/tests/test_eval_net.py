"""Fitting the evaluation net: the tuned evaluation it starts from, its integer form and the file the library reads.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_eval_net.py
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
from sprint.tests.test_tune_eval import NAMES, TEAMS, record, write_shard
from sprint.train import eval_net, tune_eval

DENSE = 2 * len(NAMES) + 1


def game_rows(seed: int, plies: int = 60) -> dict[str, np.ndarray]:
    return build_positions.encode_game({**record(seed), "moves": random_game(seed, plies=plies)}, TEAMS, 2 * len(NAMES))


def random_net(hidden: int, dense: int, seed: int) -> eval_net.EvalNet:
    torch.manual_seed(seed)
    net = eval_net.EvalNet(hidden, dense)
    with torch.no_grad():
        net.piece.uniform_(-0.4, 0.4)
        net.dense.uniform_(-0.3, 0.3)
        net.bias.uniform_(-0.2, 0.8)
        net.out.uniform_(-1.5, 1.5)
        net.out_bias.fill_(0.07)
    return net


def write_ladder(folder: Path) -> tuple[Path, Path]:
    teams, board = folder / "teams.json", folder / "leaderboard.json"
    teams.write_text(json.dumps(TEAMS))
    board.write_text(json.dumps({"players": [{"id": "strong", "rating": 2000.0}, {"id": "weak", "rating": 1900.0}]}))
    return teams, board


def test_the_tuned_evaluation_read_from_its_file_is_the_model_that_wrote_it(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model = tune_eval.EvalModel(len(NAMES))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"features": NAMES, "unit": tune_eval.UNIT, "weights": model.flat_weights()}))
    read = eval_net.linear_from_file(path, NAMES)
    rows = game_rows(11)
    arguments = [torch.from_numpy(rows[key]) for key in ("board", "feat", "phase")]
    with torch.no_grad():
        assert torch.allclose(read(*arguments), model(*arguments), atol=0.01)  # the file rounds to 1/16 centipawn


def test_a_file_fitted_for_fewer_features_gives_the_others_no_weight(tmp_path: Path) -> None:
    kept = NAMES[:5]
    model = tune_eval.EvalModel(len(kept))
    with torch.no_grad():
        model.own.fill_(0.1)
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"features": kept, "unit": tune_eval.UNIT, "weights": model.flat_weights()}))
    read = eval_net.linear_from_file(path, NAMES)
    assert read.own.shape == (2, len(NAMES)) and float(read.own[:, 5:].abs().sum()) == 0.0
    assert float(read.own[:, :5].min()) == pytest.approx(0.1, abs=1e-3)
    with pytest.raises(ValueError):
        eval_net.linear_from_file(path, NAMES[1:])


@pytest.mark.parametrize("hidden, dense", [(16, 0), (64, DENSE)])
def test_the_integer_form_follows_the_fitted_net(hidden: int, dense: int) -> None:
    net = random_net(hidden, dense, seed=hidden)
    rows = game_rows(21)
    inputs = eval_net.dense_inputs(rows["feat"], rows["phase"])
    with torch.no_grad():
        fitted = net(torch.from_numpy(rows["board"]), torch.from_numpy(inputs))[0].numpy() * eval_net.SCORE
    integers = eval_net.integer_score(net.integers(), rows["board"], inputs)
    # These nets shout (corrections of a thousand centipawns); rounding the weights moves them by a percent or so.
    assert np.abs(fitted).max() > 500.0
    assert np.abs(integers - fitted).max() <= 0.02 * np.abs(fitted).max() and np.abs(integers - fitted).mean() <= 8.0


def test_a_new_net_changes_no_score() -> None:
    net = eval_net.EvalNet(32, DENSE)
    rows = game_rows(3)
    inputs = eval_net.dense_inputs(rows["feat"], rows["phase"])
    with torch.no_grad():
        assert float(net(torch.from_numpy(rows["board"]), torch.from_numpy(inputs))[0].abs().max()) == 0.0
    assert not eval_net.integer_score(net.integers(), rows["board"], inputs).any()


def test_without_the_board_only_the_dense_inputs_count() -> None:
    torch.manual_seed(8)
    net = eval_net.EvalNet(16, DENSE, board=False)
    with torch.no_grad():
        net.out.uniform_(-1.0, 1.0)
        net.dense.uniform_(-0.3, 0.3)
    rows = game_rows(4)
    inputs = torch.from_numpy(eval_net.dense_inputs(rows["feat"], rows["phase"]))
    board = torch.from_numpy(rows["board"])
    with torch.no_grad():
        fitted = net(board, inputs)[0]
        assert torch.equal(fitted, net(torch.zeros_like(board), inputs)[0]) and float(fitted.abs().max()) > 0.0
    integers = net.integers()
    assert not integers["piece"].any()
    assert np.abs(eval_net.integer_score(integers, rows["board"], inputs.numpy()) - fitted.numpy() * eval_net.SCORE).max() <= 6.0


def test_weights_are_kept_within_what_the_integers_hold() -> None:
    net = eval_net.EvalNet(16, DENSE)
    with torch.no_grad():
        for parameter in (net.piece, net.dense, net.bias, net.out):
            parameter.fill_(1000.0)
    net.clip()
    integers = net.integers()
    assert integers["piece"].max() <= 1023 and 32 * int(integers["piece"].max()) <= 32767
    assert all(int(integers[key].max()) >= 32000 for key in ("dense", "bias", "out"))  # at the limit, not wrapped


@pytest.mark.parametrize("dense", [0, DENSE])
def test_the_file_holds_the_integers(tmp_path: Path, dense: int) -> None:
    integers = random_net(32, dense, seed=9).integers()
    path = tmp_path / "net.bin"
    eval_net.write_net(path, integers, NAMES)
    assert path.stat().st_size == 24 + 2 * 32 * (768 + dense + 2) + (len(" ".join(NAMES)) if dense else 0)
    read, names = eval_net.read_net(path)
    assert names == (NAMES if dense else [])
    assert all(np.array_equal(read[key], integers[key]) for key in integers)
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError):
        eval_net.read_net(path)


def test_the_library_computes_the_same_integers(tmp_path: Path) -> None:
    if not hasattr(pywrap, "read_eval_net"):
        pytest.skip("this library build has no evaluation net")
    weights = [0] * pywrap.eval_weight_count()
    for hidden, dense in ((16, 0), (256, DENSE)):
        path = tmp_path / f"net-{hidden}-{dense}.bin"
        integers = random_net(hidden, dense, seed=hidden + dense).integers()
        eval_net.write_net(path, integers, NAMES)
        data = pywrap.read_eval_net(path)
        moves = random_game(31 + hidden, plies=70)
        rows = game_rows(31 + hidden, plies=70)
        expected = eval_net.integer_score(integers, rows["board"], eval_net.dense_inputs(rows["feat"], rows["phase"]))
        board = FowBoard()
        for row, uci in enumerate(moves):
            assert pywrap.evaluate(board.fen(), weights, data) == expected[row], (hidden, dense, row, board.fen())
            board.push(chess.Move.from_uci(uci))


def test_fit_learns_what_a_sum_cannot() -> None:
    # The mover wins when exactly one of two squares holds its pawn: no weighted sum of the squares says that.
    torch.manual_seed(1)
    boards = torch.zeros(4, 64, dtype=torch.uint8)
    boards[1, 8] = boards[2, 9] = boards[3, 8] = boards[3, 9] = 1
    repeat = 256
    data = {"board": boards.repeat(repeat, 1), "dense": torch.zeros(4 * repeat, 0, dtype=torch.int8),
            "target": torch.tensor([0.0, 1.0, 1.0, 0.0]).repeat(repeat), "weight": torch.ones(4 * repeat),
            "base": torch.zeros(4 * repeat), "sf_known": torch.zeros(4 * repeat), "sf_target": torch.zeros(4 * repeat)}
    rows = torch.arange(4 * repeat)
    net = eval_net.EvalNet(16, 0)
    history = eval_net.fit(net, data, rows, rows, epochs=60, batch=64, lr=0.01, aux_weight=0.0, decay=0.0, seed=0)
    assert history[-1]["net"] < 0.2 < 0.69 < history[0]["net"] + 0.1


def test_with_no_result_gradient_the_hidden_layer_learns_from_the_scores_alone() -> None:
    rows = game_rows(5)
    board, inputs = torch.from_numpy(rows["board"]), torch.from_numpy(eval_net.dense_inputs(rows["feat"], rows["phase"]))
    target = torch.ones(len(board))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for share, reaches in ((0.0, False), (0.5, True), (1.0, True)):
        torch.manual_seed(2)
        net = eval_net.EvalNet(16, DENSE, result_grad=share)
        with torch.no_grad():
            net.out.fill_(0.5)
        bce(net(board, inputs)[0], target).backward()
        assert bool(net.piece.grad.abs().sum() > 0) is reaches and float(net.out.grad.abs().sum()) > 0.0
        net.zero_grad()
        bce(net(board, inputs)[1], target).backward()
        assert float(net.piece.grad.abs().sum()) > 0.0  # the Stockfish output always teaches the layer


def test_the_teacher_forecasts_results_from_the_score_it_is_given() -> None:
    # Results follow the score and not the tuned evaluation: the teacher has to lean on the score.
    generator = torch.Generator().manual_seed(4)
    rows = 4000
    score = torch.randn(rows, generator=generator) * 300.0
    data = {"base": torch.randn(rows, generator=generator), "sf": score, "sf_known": torch.ones(rows),
            "target": (torch.rand(rows, generator=generator) < torch.sigmoid(score / 150.0)).to(torch.float32),
            "weight": torch.ones(rows)}
    data["sf_known"][::10] = 0.0
    forecast = eval_net.teacher_logits(data, torch.arange(0, rows, 2))
    unseen = torch.arange(1, rows, 2)
    assert float(torch.corrcoef(torch.stack([forecast[unseen], score[unseen]]))[0, 1]) > 0.95
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    assert float(bce(forecast[unseen], data["target"][unseen])) < float(bce(data["base"][unseen], data["target"][unseen])) - 0.2


def test_a_forecast_from_further_on_stays_inside_its_game() -> None:
    # Two games of five and three positions; the forecast two plies on, and the result where the game is over by then.
    data = {"left": torch.tensor([5, 4, 3, 2, 1, 3, 2, 1]), "target": torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])}
    forecast = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    chance = torch.sigmoid(forecast)
    aim = eval_net.forecast_target(data, forecast, 0.0, 2)
    assert torch.allclose(aim, torch.stack([chance[2], chance[3], chance[4], data["target"][3], data["target"][4],
                                            chance[7], data["target"][6], data["target"][7]]))
    assert torch.allclose(eval_net.forecast_target(data, forecast, 0.0, 0), chance)
    assert torch.allclose(eval_net.forecast_target(data, forecast, 0.25, 2), 0.25 * data["target"] + 0.75 * aim)
    with pytest.raises(ValueError):
        eval_net.forecast_target(data, forecast, 0.5, 3)


def test_the_rating_edge_is_the_movers_and_its_scale_is_found() -> None:
    arrays = {"white_team": np.array([0, 0, 1, -1], dtype=np.int16), "black_team": np.array([1, 1, 0, 0], dtype=np.int16),
              "ply": np.array([0, 1, 0, 3], dtype=np.uint16)}
    edge = eval_net.rating_edge(arrays, torch.tensor([1900.0, 1500.0]))
    unit = np.log(10.0)  # 400 points
    assert torch.allclose(edge, torch.tensor([unit, -unit, -unit, unit]).to(edge.dtype))  # an unknown team is 1500
    generator = torch.Generator().manual_seed(6)
    spread = torch.randn(20000, generator=generator)
    target = (torch.rand(20000, generator=generator) < torch.sigmoid(0.6 * spread)).to(torch.float32)
    assert eval_net.fitted_scale(torch.zeros(20000), spread, target, torch.ones(20000)) == pytest.approx(0.6, abs=0.05)


def test_main_writes_a_net_and_its_report(tmp_path: Path) -> None:
    data = tmp_path / "positions"
    data.mkdir()
    write_shard(data, [record(seed, "1-0" if seed % 2 else "0-1") for seed in range(60)])
    scores = tmp_path / "scores"
    scores.mkdir()
    rows = len(np.load(data / "pos-00000.npz")["result"])
    labels = np.random.default_rng(0).integers(-300, 300, rows).astype(np.int16)
    labels[::7] = eval_net.NO_SCORE
    np.save(scores / "sf-00000.npy", labels)
    teams, board = write_ladder(tmp_path)
    linear = tmp_path / "eval.json"
    linear.write_text(json.dumps({"features": NAMES, "unit": tune_eval.UNIT,
                                  "weights": tune_eval.EvalModel(len(NAMES)).flat_weights()}))
    out = tmp_path / "run"
    arguments = ["--data", str(data), "--teams", str(teams), "--leaderboard", str(board), "--linear", str(linear),
                 "--out", str(out), "--scores", str(scores), "--hidden", "16", "--dense", "--epochs", "2", "--batch", "256",
                 "--holdout-every", "5", "--device", "cpu"]
    assert eval_net.main(arguments) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["rows"] == rows and 0 < report["held_out"] < rows and report["scored"] == pytest.approx(6 / 7, abs=0.01)
    assert len(report["epochs"]) == 2 and report["epochs"][-1]["aux"] > 0.0
    assert abs(report["val_loss"]["net_integers"] - report["val_loss"]["net"]) < 0.01
    assert 0.0 < report["train_loss"]["net"] < report["train_loss"]["tuned"] + 0.05 < 2.0
    net, names = eval_net.read_net(out / "net.bin")
    assert net["piece"].shape == (768, 16) and net["dense"].shape == (DENSE, 16) and names == NAMES
    assert "teacher" not in report["val_loss"]
    assert eval_net.main([*arguments, "--result-share", "0.3", "--ahead", "4", "--know-ratings"]) == 0
    assert json.loads((out / "report.json").read_text())["rating_scale"] is not None
    assert json.loads((out / "report.json").read_text())["val_loss"]["teacher"] > 0.0
    with pytest.raises(ValueError):
        np.save(scores / "sf-00000.npy", labels[:-1])
        eval_net.main(arguments)
