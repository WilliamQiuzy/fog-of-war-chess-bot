"""Batched move scoring must be the network-only bot's scoring."""
from __future__ import annotations

import random

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.bot.net_bot import move_scores  # noqa: E402
from sprint.rl.moves import encode_moves, entropy_and_divergence, move_log_probs, pad_moves  # noqa: E402
from sprint.starter_rules import FowBoard, fow_moves  # noqa: E402

PROMOTION_FEN = {chess.WHITE: "8/P6k/8/8/8/8/6p1/K7 w - - 0 1", chess.BLACK: "8/P6k/8/8/8/8/6p1/K7 b - - 0 1"}


def _positions() -> list[tuple[chess.Color, list[chess.Move]]]:
    rng = random.Random(5)
    board = FowBoard()
    found = []
    for _ in range(12):
        moves = fow_moves(board)
        found.append((board.turn, moves))
        board.push(rng.choice(moves))
    for side, fen in PROMOTION_FEN.items():
        found.append((side, fow_moves(FowBoard(fen))))
    return found


def test_log_probs_match_the_bot_for_both_colours_and_promotions() -> None:
    generator = torch.Generator().manual_seed(0)
    positions = _positions()
    out = {"policy": torch.randn(len(positions), 4096, generator=generator),
           "promo": torch.randn(len(positions), 4, 64, generator=generator)}
    index, promo, count = pad_moves([encode_moves(moves, side) for side, moves in positions])
    got = move_log_probs(out, torch.from_numpy(index), torch.from_numpy(promo), torch.from_numpy(count))
    assert any(move.promotion for _, moves in positions for move in moves)
    for row, (side, moves) in enumerate(positions):
        scores = move_scores({"policy": out["policy"][row].numpy(), "promo": out["promo"][row].numpy()}, moves, side)
        expected = scores - np.log(np.exp(scores - scores.max()).sum()) - scores.max()
        assert np.allclose(got[row, :len(moves)].numpy(), expected, atol=1e-5)
        assert torch.isinf(got[row, len(moves):]).all()
        assert got[row].exp().sum().item() == pytest.approx(1.0, abs=1e-5)


def test_temperature_sharpens_and_padding_never_gets_weight() -> None:
    out = {"policy": torch.zeros(1, 4096), "promo": torch.zeros(1, 4, 64)}
    moves = [chess.Move.from_uci("e2e4"), chess.Move.from_uci("d2d4")]
    out["policy"][0, chess.E2 * 64 + chess.E4] = 1.0
    index, promo, count = pad_moves([encode_moves(moves, chess.WHITE)], width=5)
    args = (torch.from_numpy(index), torch.from_numpy(promo), torch.from_numpy(count))
    plain, sharp = move_log_probs(out, *args), move_log_probs(out, *args, temperature=0.5)
    assert plain.shape == (1, 5) and sharp[0, 0] > plain[0, 0] > plain[0, 1] > sharp[0, 1]
    assert plain[0, 2:].exp().sum().item() == 0.0


def test_entropy_and_divergence_ignore_padding() -> None:
    log_probs = torch.log(torch.tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]]))
    reference = torch.log(torch.tensor([[0.25, 0.75, 0.0], [1.0, 0.0, 0.0]]))
    entropy, divergence = entropy_and_divergence(log_probs, reference)
    assert entropy.tolist() == pytest.approx([np.log(2.0), 0.0])
    assert divergence.tolist() == pytest.approx([0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75), 0.0])
    assert entropy_and_divergence(log_probs)[1].tolist() == [0.0, 0.0]
