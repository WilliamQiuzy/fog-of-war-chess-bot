"""The observation-history network: input planes, residual trunk, heads and losses.

Inputs are only things the player knew at decision time.  One forward pass
gives a move prior, a win/draw/loss estimate, a guess at where hidden enemy
pieces are, whether the player is probably in check, and for every move the
chance that it leaves the player's king capturable (``risk``) and the material
the reply to it is expected to win by captures (``hang``).  A last head (``truth``) rates
every move by the win probability a chess engine would give it on the true board, which
the player never saw: it is trained on archived games, where that board is known.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as nnf
from torch import nn

from sprint.data import features as F

_SCALAR_PLANES = 2 + len(F.CAPTURABLE_TYPES) + 2  # castling rights, captured counts, ply, clock
PLANES = F.HISTORY * F.OBS_CLASSES + 6 + 3 + 8 + _SCALAR_PLANES
BELIEF_CLASSES = 7  # no enemy piece, or enemy pawn..king
LOSS_WEIGHTS = {"policy": 1.0, "value": 1.0, "belief": 0.5, "danger": 0.5, "check": 0.2, "promo": 0.1,
                "risk": 1.0, "hang": 1.0, "truth": 2.0}
# State-dict prefixes of the heads a checkpoint (and so a bot) may lack: older ones predate them.
RISK_HEAD = ("risk_from.", "risk_to.")
HANG_HEAD = ("hang_from.", "hang_to.")
TRUTH_HEAD = ("truth_from.", "truth_to.")
OPTIONAL_HEADS = ("danger.", *RISK_HEAD, *HANG_HEAD, *TRUTH_HEAD)


def build_planes(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Float input planes of shape (batch, PLANES, 8, 8); square ``s`` is [s // 8, s % 8]."""
    obs = batch["obs"].to(torch.int64)
    size = obs.shape[0]
    history = nnf.one_hot(obs, F.OBS_CLASSES).permute(0, 1, 3, 2).reshape(size, -1, 64)
    seen = nnf.one_hot(batch["seen_type"].to(torch.int64), 7)[..., 1:].permute(0, 2, 1)
    ages = torch.stack(
        [batch["seen_age"] / F.AGE_CAP, batch["unseen_age"] / F.AGE_CAP, batch["lost_now"].to(torch.float32)],
        dim=1,
    )
    own_moves = nnf.one_hot(batch["own_moves"].to(torch.int64), F.NO_SQUARE + 1)[..., : F.NO_SQUARE]
    rights = batch["rights"].to(torch.int64)
    scalars = torch.cat(
        [
            torch.stack([rights & 1, (rights >> 1) & 1], dim=1).to(torch.float32),
            batch["captured"].to(torch.float32) / 8.0,
            (batch["ply"].to(torch.float32) / 200.0).clamp(max=1.0).unsqueeze(1),
            (batch["clock"].to(torch.float32) / 180.0).clamp(0.0, 2.0).unsqueeze(1),
        ],
        dim=1,
    )
    planes = torch.cat(
        [
            history.to(torch.float32),
            seen.to(torch.float32),
            ages.to(torch.float32),
            own_moves.to(torch.float32),
            scalars.unsqueeze(-1).expand(-1, -1, 64),
        ],
        dim=1,
    )
    return planes.reshape(size, PLANES, 8, 8)


class _Block(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = nnf.relu(self.norm1(self.conv1(x)))
        y = self.norm2(self.conv2(y))
        return nnf.relu(x + y)


class FogNet(nn.Module):
    """Residual tower over the 8x8 board with a from-square/to-square policy head."""

    def __init__(self, channels: int = 128, blocks: int = 10, policy_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(PLANES, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU()
        )
        self.tower = nn.Sequential(*[_Block(channels) for _ in range(blocks)])
        self.policy_from = nn.Conv2d(channels, policy_dim, 1)
        self.policy_to = nn.Conv2d(channels, policy_dim, 1)
        self.policy_scale = 1.0 / math.sqrt(policy_dim)
        # Does this move lose on the spot?  Same from-square/to-square form as the policy.
        self.risk_from = nn.Conv2d(channels, policy_dim, 1)
        self.risk_to = nn.Conv2d(channels, policy_dim, 1)
        # How much material does the reply to this move win?  Same form again.
        self.hang_from = nn.Conv2d(channels, policy_dim, 1)
        self.hang_to = nn.Conv2d(channels, policy_dim, 1)
        self.promo = nn.Conv2d(channels, 4, 1)
        self.belief = nn.Conv2d(channels, BELIEF_CLASSES, 1)
        self.danger = nn.Conv2d(channels, 1, 1)  # is each square attacked by an enemy piece right now
        self.value = nn.Sequential(
            nn.Conv2d(channels, 32, 1), nn.ReLU(), nn.Flatten(), nn.Linear(32 * 64, 128), nn.ReLU(), nn.Linear(128, 3)
        )
        self.check = nn.Sequential(nn.Conv2d(channels, 8, 1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 64, 1))
        # What would an engine say of this move on the true board?  Same form again (built last, so that the
        # weights of every older head come out of a seeded start exactly as they did before this one existed).
        self.truth_from = nn.Conv2d(channels, policy_dim, 1)
        self.truth_to = nn.Conv2d(channels, policy_dim, 1)

    def forward(self, planes: torch.Tensor) -> dict[str, torch.Tensor]:
        trunk = self.tower(self.stem(planes))
        size = trunk.shape[0]
        origin = self.policy_from(trunk).flatten(2)
        target = self.policy_to(trunk).flatten(2)
        policy = torch.einsum("bdf,bdt->bft", origin, target) * self.policy_scale
        risk = torch.einsum("bdf,bdt->bft", self.risk_from(trunk).flatten(2), self.risk_to(trunk).flatten(2))
        hang = torch.einsum("bdf,bdt->bft", self.hang_from(trunk).flatten(2), self.hang_to(trunk).flatten(2))
        truth = torch.einsum("bdf,bdt->bft", self.truth_from(trunk).flatten(2), self.truth_to(trunk).flatten(2))
        return {
            "policy": policy.reshape(size, 4096),
            "risk": (risk * self.policy_scale).reshape(size, 4096),
            "hang": (hang * self.policy_scale).reshape(size, 4096),
            "truth": (truth * self.policy_scale).reshape(size, 4096),
            "promo": self.promo(trunk).flatten(2),
            "belief": self.belief(trunk).flatten(2),
            "danger": self.danger(trunk).flatten(1),
            "value": self.value(trunk),
            "check": self.check(trunk).squeeze(1),
        }


def compute_losses(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    policy_weight: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Per-head losses (plus their weighted ``total``) and plain-number metrics."""
    rows = torch.arange(batch["result"].shape[0], device=batch["result"].device)
    move_to = batch["move_to"].to(torch.int64)
    played = batch["move_from"].to(torch.int64) * 64 + move_to
    logits = out["policy"].float().masked_fill(~batch["legal"], float("-inf"))
    policy_each = nnf.cross_entropy(logits, played, reduction="none")
    weight = policy_weight.to(policy_each.dtype)
    policy = (policy_each * weight).sum() / weight.sum().clamp(min=1e-6)

    result = batch["result"].to(torch.int64)
    value = nnf.cross_entropy(out["value"].float(), result)

    board = batch["board"].to(torch.int64)
    enemy_type = torch.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + 1, torch.zeros_like(board))
    hidden = batch["obs"][:, -1] == F.OBS_UNKNOWN
    belief_logits = out["belief"].float()
    belief_each = nnf.cross_entropy(belief_logits, enemy_type, reduction="none")
    belief = (belief_each * hidden).sum() / hidden.sum().clamp(min=1)

    danger_target = batch["danger"].to(torch.float32)
    danger_logits = out["danger"].float()
    danger = nnf.binary_cross_entropy_with_logits(danger_logits, danger_target)

    in_check = batch["in_check"].to(torch.float32)
    check = nnf.binary_cross_entropy_with_logits(out["check"].float(), in_check)

    promo_code = batch["promo"].to(torch.int64)
    promoting = promo_code > 0
    promo_logits = out["promo"].float()[rows, :, move_to]
    promo_each = nnf.cross_entropy(promo_logits, (promo_code - 1).clamp(min=0), reduction="none")
    promo = (promo_each * promoting).sum() / promoting.sum().clamp(min=1)

    legal = batch["legal"]
    losing = batch["loses"] & legal
    risk_logits = out["risk"].float()
    risk_each = nnf.binary_cross_entropy_with_logits(risk_logits, losing.to(torch.float32), reduction="none")
    risk = (risk_each * legal).sum() / legal.sum().clamp(min=1)

    # The sigmoid of the hang head is the expected share of HANG_FULL the reply wins.
    hang_target = batch["hang"]
    hang_logits = out["hang"].float()
    hang_each = nnf.binary_cross_entropy_with_logits(hang_logits, hang_target, reduction="none")
    hang = (hang_each * legal).sum() / legal.sum().clamp(min=1)

    losses = {"policy": policy, "value": value, "belief": belief, "danger": danger, "check": check,
              "promo": promo, "risk": risk, "hang": hang}
    if "truth" in batch:  # the sigmoid of the head is the mover's win probability after the move, as an engine rates it
        truth_logits = out["truth"].float()
        known = batch["truth_known"]
        truth_each = nnf.binary_cross_entropy_with_logits(truth_logits, batch["truth"], reduction="none")
        losses["truth"] = (truth_each * known).sum() / known.sum().clamp(min=1)
    losses["total"] = sum(LOSS_WEIGHTS[name] * loss for name, loss in losses.items())

    with torch.no_grad():
        counted = weight > 0
        top3 = logits.topk(3, dim=1).indices
        guess = belief_logits.argmax(dim=1)
        hidden_enemy = hidden & (enemy_type > 0)
        flagged = (risk_logits > 0) & legal
        # Where a position offers both kinds of move, is the move rated safest really safe?
        safest = risk_logits.masked_fill(~legal, float("inf")).argmin(dim=1)
        mixed = losing.any(dim=1) & (legal & ~losing).any(dim=1)
        hang_guess = torch.sigmoid(hang_logits)
        costly = (hang_target >= 0.3) & legal  # a minor piece or more
        metrics = {
            "hang_mean": _mean(hang_target[legal]),
            "hang_error": _mean((hang_guess - hang_target).abs()[legal]),
            "hang_costly_guess": _mean(hang_guess[costly]),
            "hang_free_guess": _mean(hang_guess[(hang_target == 0) & legal]),
            "hang_played": _mean(hang_target[rows, played]),
            "risk_recall": _mean(flagged[losing]),
            "risk_precision": _mean(losing[flagged]),
            "risk_safe_pick": _mean(~losing[rows, safest][mixed]),
            "risk_blunder_recall": _mean(flagged[rows, played][batch["move_loses"]]),
            "risk_rate": _mean(losing[legal]),
            "policy_top1": _mean((top3[:, 0] == played)[counted]),
            "policy_top3": _mean((top3 == played.unsqueeze(1)).any(dim=1)[counted]),
            "value_acc": _mean(out["value"].argmax(dim=1) == result),
            "belief_hidden_acc": _mean((guess == enemy_type)[hidden]),
            "belief_enemy_recall": _mean((guess == enemy_type)[hidden_enemy]),
            "danger_acc": _mean((danger_logits > 0) == batch["danger"]),
            "danger_recall": _mean((danger_logits > 0)[batch["danger"]]),
            "check_acc": _mean((out["check"] > 0) == batch["in_check"]),
            "check_recall": _mean((out["check"] > 0)[batch["in_check"]]),
            "check_precision": _mean(batch["in_check"][out["check"] > 0]),
            "check_rate": _mean(batch["in_check"]),
        }
        if "truth" in batch:
            metrics.update(_truth_metrics(truth_logits, batch["truth"], batch["truth_known"], played))
    return losses, metrics


def _truth_metrics(logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor, played: torch.Tensor) -> dict[str, float]:
    """How well the truth head ranks the judged moves.  A row is judged when it has two judged moves or more.

    ``regret``: what the best judged move is worth above the judged move the head rates highest (and, as
    ``played_regret``, above the move played, in the rows where that one is judged).
    """
    rows = torch.arange(target.shape[0], device=target.device)
    judged = known.sum(dim=1) >= 2
    best = target.masked_fill(~known, -1.0).max(dim=1).values
    pick = logits.masked_fill(~known, float("-inf")).argmax(dim=1)
    return {
        "truth_error": _mean((torch.sigmoid(logits) - target).abs()[known]),
        "truth_regret": _mean((best - target[rows, pick])[judged]),
        "truth_played_regret": _mean((best - target[rows, played])[judged & known[rows, played]]),
        "truth_best": _mean(best[judged]),
        "truth_rows": _mean(judged),
    }


def _mean(flags: torch.Tensor) -> float:
    return float(flags.to(torch.float32).mean()) if flags.numel() else float("nan")
