"""The policy as a distribution over the legal moves, for whole batches at once.

Same scoring as ``sprint.bot.net_bot.move_scores``: a move's logit is its from-to entry of the
policy head, and promotions to one square share that entry plus the log-probability of the piece
from the promotion head at the destination.
"""
from __future__ import annotations

import chess
import numpy as np
import torch

from sprint.data import features as F

PAD_INDEX = 0  # padding of the from-to index; the count says which entries are moves


def encode_moves(moves: list[chess.Move], side: chess.Color) -> tuple[np.ndarray, np.ndarray]:
    """From-to policy indices (int16) and promotion codes (uint8, 0 = none) of ``moves``, in canonical squares."""
    index = np.fromiter((F.policy_index(move.from_square, move.to_square, side) for move in moves),
                        dtype=np.int16, count=len(moves))
    promo = np.fromiter((F.PROMO_CODES[move.promotion] for move in moves), dtype=np.uint8, count=len(moves))
    return index, promo


def pad_moves(rows: list[tuple[np.ndarray, np.ndarray]], width: int | None = None) -> tuple[np.ndarray, np.ndarray,
                                                                                         np.ndarray]:
    """Stack per-decision move arrays into (index, promo, count), padded to the longest list (or ``width``)."""
    count = np.fromiter((len(index) for index, _ in rows), dtype=np.int16, count=len(rows))
    width = max(int(count.max(initial=0)), 1) if width is None else width
    index = np.full((len(rows), width), PAD_INDEX, dtype=np.int16)
    promo = np.zeros((len(rows), width), dtype=np.uint8)
    for row, (move_index, move_promo) in enumerate(rows):
        index[row, :len(move_index)] = move_index
        promo[row, :len(move_promo)] = move_promo
    return index, promo, count


def move_log_probs(out: dict[str, torch.Tensor], index: torch.Tensor, promo: torch.Tensor, count: torch.Tensor,
                   temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of every listed move, shape (batch, width); padding gets -inf.

    ``out`` is the network's output (``policy`` (batch, 4096), ``promo`` (batch, 4, 64)); ``index``,
    ``promo`` and ``count`` are ``pad_moves`` arrays as tensors on the same device.
    """
    index = index.to(torch.int64)
    promo = promo.to(torch.int64)
    scores = out["policy"].float().gather(1, index)
    piece = torch.log_softmax(out["promo"].float(), dim=1).flatten(1)  # (batch, 4 * 64): piece row, then square
    promoting = promo > 0
    scores = scores + torch.where(promoting, piece.gather(1, (promo - 1).clamp(min=0) * 64 + index % 64), 0.0)
    listed = torch.arange(index.shape[1], device=index.device).unsqueeze(0) < count.to(torch.int64).unsqueeze(1)
    return torch.log_softmax((scores / temperature).masked_fill(~listed, float("-inf")), dim=1)


def entropy_and_divergence(log_probs: torch.Tensor, reference: torch.Tensor | None = None
                           ) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row: entropy of ``log_probs`` and its KL divergence from ``reference`` (zero without one)."""
    listed = torch.isfinite(log_probs)
    safe = log_probs.masked_fill(~listed, 0.0)
    probs = safe.exp() * listed
    entropy = -(probs * safe).sum(dim=1)
    if reference is None:
        return entropy, torch.zeros_like(entropy)
    other = reference.masked_fill(~listed, 0.0)
    return entropy, (probs * (safe - other)).sum(dim=1)
