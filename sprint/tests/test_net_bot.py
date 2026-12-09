"""The network-only bot: move scoring, and a real game through the official referee."""
from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.arena.local import GameResult, summarize  # noqa: E402
from sprint.bot.model_io import load_net, predict  # noqa: E402
from sprint.bot.net_bot import NetPlayer, move_scores  # noqa: E402
from sprint.data import features as F  # noqa: E402
from sprint.starter_rules import run_match  # noqa: E402
from sprint.train.model import FogNet  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
START_WHITE = "RNBQKBNRPPPPPPPP----------------????????????????????????????????"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("net") / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
    return path


def test_move_scores_pick_out_the_policy_entry_in_canonical_squares() -> None:
    outputs = {"policy": np.zeros(4096), "promo": np.zeros((4, 64))}
    black_move = chess.Move.from_uci("e7e5")  # canonical e2e4 for Black
    outputs["policy"][chess.E2 * 64 + chess.E4] = 5.0
    legal = [chess.Move.from_uci("d7d5"), black_move]
    assert move_scores(outputs, legal, chess.BLACK).argmax() == 1
    assert move_scores(outputs, [chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")], chess.WHITE).argmax() == 0


def test_promotion_piece_comes_from_the_promotion_head_at_the_destination() -> None:
    outputs = {"policy": np.zeros(4096), "promo": np.zeros((4, 64))}
    outputs["promo"][3, chess.A8] = 4.0  # knight, canonical destination a8
    white = [chess.Move.from_uci(f"a7a8{piece}") for piece in "qrbn"]
    assert white[int(move_scores(outputs, white, chess.WHITE).argmax())].promotion == chess.KNIGHT
    black = [chess.Move.from_uci(f"a2a1{piece}") for piece in "qrbn"]  # Black's a1 is canonical a8
    assert black[int(move_scores(outputs, black, chess.BLACK).argmax())].promotion == chess.KNIGHT
    outputs["promo"][:, chess.A8] = 0.0
    outputs["promo"][3, chess.A7] = 4.0  # the origin square must not matter
    assert len(set(move_scores(outputs, white, chess.WHITE).round(6).tolist())) == 1


def test_predict_returns_probabilities_of_the_documented_shapes(checkpoint: Path) -> None:
    from sprint.bot.encoder import LiveEncoder

    encoder = LiveEncoder(chess.WHITE)
    encoder.observe(START_WHITE)
    outputs = predict(load_net(checkpoint), encoder.inputs(clock=180.0))
    assert outputs["policy"].shape == (4096,) and outputs["promo"].shape == (4, 64)
    assert outputs["belief"].shape == (7, 64) and outputs["danger"].shape == (64,)
    assert outputs["value"].sum() == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(outputs["belief"].sum(axis=0), 1.0, atol=1e-5)
    assert 0.0 <= outputs["check"] <= 1.0


def test_player_returns_a_legal_move_and_is_deterministic_when_greedy(checkpoint: Path) -> None:
    model = load_net(checkpoint)
    moves = []
    for _ in range(2):
        player = NetPlayer(chess.WHITE, model)
        player.observe(START_WHITE)
        moves.append(player.choose(180.0))
    assert moves[0] == moves[1]
    assert moves[0] in chess.Board().pseudo_legal_moves


def test_sampling_stops_after_the_configured_number_of_own_moves(checkpoint: Path) -> None:
    model = load_net(checkpoint)

    def first_two(seed: int) -> list[chess.Move]:
        player = NetPlayer(chess.WHITE, model, temperature=5.0, seed=seed, sample_moves=1)
        player.observe(START_WHITE)
        first = player.choose(180.0)
        player.record(first)
        board = chess.Board()
        board.push(first)
        from sprint.starter_rules import observation, FowBoard
        fow = FowBoard()
        fow.push(first)
        player.observe(observation(fow, chess.WHITE))
        fow.push(chess.Move.from_uci("a7a6"))
        player.observe(observation(fow, chess.WHITE))
        return [first, player.choose(178.0)]

    games = [first_two(seed) for seed in range(12)]
    assert len({game[0] for game in games}) > 1  # the first move is sampled
    by_first: dict[chess.Move, set[chess.Move]] = {}
    for first, second in games:
        by_first.setdefault(first, set()).add(second)
    assert all(len(seconds) == 1 for seconds in by_first.values())  # the second is greedy


def test_a_full_game_against_the_random_starter_has_no_protocol_failure(checkpoint: Path, monkeypatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.chdir(REPO)
    net = [sys.executable, "-m", "sprint.bot.net_bot", "--checkpoint", str(checkpoint), "--temperature", "1", "--seed", "3"]
    rand = [sys.executable, "starter/uniform_random.py", "--seed", "5"]
    for white, black in ((net, rand), (rand, net)):
        replay = run_match(white, black, base=30, increment=0.5, max_plies=120)
        assert "failedSide" not in replay, replay.get("reason")
        assert replay["result"] in ("1-0", "0-1", "1/2-1/2")


def test_summary_counts_points_colours_and_failures() -> None:
    games = [
        GameResult(0, True, "1-0", "King capturable", 40, None, 0.1),
        GameResult(0, False, "1-0", "King capturable", 30, None, 0.1),
        GameResult(1, True, "1/2-1/2", "Threefold repetition", 80, None, 0.1),
        GameResult(1, False, "1-0", "Illegal move: a1a1", 10, "black", 0.1),
        GameResult(2, True, "1-0", "Time forfeit", 10, "black", 0.1),
    ]
    summary = summarize(games)
    assert summary["overall"] == {"games": 5, "wins": 2, "draws": 1, "losses": 2, "score": 0.5}
    assert summary["a_white"]["score"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-4)
    assert summary["a_black"]["wins"] == 0
    assert summary["a_failures"] == 1 and summary["b_failures"] == 1
    assert summary["distinct_games"] == 2  # no digests given: one "game" per colour


def test_summary_reports_how_many_games_were_actually_different() -> None:
    same = [GameResult(pair, True, "1-0", "King capturable", 40, None, 0.1, moves_digest="abc") for pair in range(5)]
    other = [GameResult(9, True, "0-1", "King capturable", 30, None, 0.1, moves_digest="xyz")]
    assert summarize(same + other)["distinct_games"] == 2
