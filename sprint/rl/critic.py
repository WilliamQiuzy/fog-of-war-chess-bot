"""The training-time critic: a value network that sees the true board.

The policy acts on observations alone; the critic only scores positions for the advantage
estimate, where knowing the hidden pieces -- and which kind of opponent sits across the board --
removes much of the noise in a win/loss signal.  It is never part of a bot.
"""
from __future__ import annotations

import torch
import torch.nn.functional as nnf
from torch import nn

from sprint.data import features as F
from sprint.rl.game import EXTRAS
from sprint.rl.kinds import KINDS

# Own and enemy piece planes, then the scalars and the opponent's kind as full planes.
CRITIC_PLANES = (F.BOARD_CLASSES - 1) + EXTRAS + len(KINDS)


def critic_planes(board: torch.Tensor, extras: torch.Tensor, kind: torch.Tensor) -> torch.Tensor:
    """Float planes (batch, CRITIC_PLANES, 8, 8) from true-board codes (batch, 64), the scalars
    (batch, EXTRAS) and the opponent's kind (batch)."""
    pieces = nnf.one_hot(board.to(torch.int64), F.BOARD_CLASSES)[..., 1:].permute(0, 2, 1).to(torch.float32)
    opponent = nnf.one_hot(kind.to(torch.int64), len(KINDS)).to(torch.float32)
    scalars = torch.cat([extras.to(torch.float32), opponent], dim=1).unsqueeze(-1).expand(-1, -1, 64)
    return torch.cat([pieces, scalars], dim=1).reshape(board.shape[0], CRITIC_PLANES, 8, 8)


class _Residual(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = nnf.relu(self.norm1(self.conv1(x)))
        return nnf.relu(x + self.norm2(self.conv2(y)))


class BoardCritic(nn.Module):
    """Expected result (+1 win, -1 loss) for the side to move, from the full position and the opponent's kind."""

    def __init__(self, channels: int = 96, blocks: int = 6) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(CRITIC_PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.tower = nn.Sequential(*[_Residual(channels) for _ in range(blocks)])
        self.head = nn.Sequential(
            nn.Conv2d(channels, 16, 1), nn.ReLU(), nn.Flatten(), nn.Linear(16 * 64, 128), nn.ReLU(), nn.Linear(128, 1)
        )

    def forward(self, planes: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(self.tower(self.stem(planes))).squeeze(1).float())
