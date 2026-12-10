"""Shared pieces of the Greek Gift cloning experiment: data loading, bot-style move ranking, metrics."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

from sprint.data import features as F
from sprint.train.data import Samples
from sprint.train.model import FogNet, build_planes

ROOT = Path.home() / "fow-sprint"
TEAM = os.environ.get("CLONE_TEAM", "gg")  # "gg" = Greek Gift (the first experiment), "kv" = Knight Vision
DATA = ROOT / f"data/{TEAM}-clone"
RUNS = ROOT / f"runs/{TEAM}-clone"
GAMES = ROOT / f"runs/analysis/leader-2026-11-22/{TEAM}.jsonl"
BASE_CHECKPOINT = ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt"
_SHARD_NAME = re.compile(r"ds-\d{5}\.npz")
HANG_HEAD = ("hang_from.", "hang_to.")
_EXTRA_ROWS = ("target", "version", "opp_version")
_OPTIONAL_ROWS = ("hist",)  # hash of the imitated team's full observation and own-move history (newer builds only)


def split(name: str) -> str:
    """Folder name of one of this team's splits: split("test") -> "kv-test"."""
    return f"{TEAM}-{name}"
_EXTRA_GAMES = ("g_id", "g_created", "g_side", "g_version", "g_result", "g_plies")
PIECE_VALUES = np.array([0, 1, 3, 3, 5, 9, 0], dtype=np.int64)  # index: piece type 0..6


@dataclass(frozen=True)
class Split:
    """One split: trainer tensors (on the CPU) plus per-row and per-game extras as NumPy arrays."""

    samples: Samples
    rows: dict[str, np.ndarray]    # target, version, opp_version, ply, game, color, material, result, move_loses
    games: dict[str, np.ndarray]   # g_id, g_created, g_side, g_version, g_result, g_plies

    @property
    def targets(self) -> np.ndarray:
        """Row numbers of the decisions made by the team being imitated."""
        return np.flatnonzero(self.rows["target"])


def material_balance(board: np.ndarray) -> np.ndarray:
    """Mover's material minus the opponent's on the true board (P=1, N=B=3, R=5, Q=9)."""
    board = board.astype(np.int64)
    own = np.where((board >= F.BOARD_OWN) & (board < F.BOARD_ENEMY), board - F.BOARD_OWN + 1, 0)
    enemy = np.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + 1, 0)
    return PIECE_VALUES[own].sum(axis=1) - PIECE_VALUES[enemy].sum(axis=1)


def load_split(name: str, data: Path = DATA) -> Split:
    """Load ``data/name`` with the trainer's loader and the extra arrays in the same shard order.

    ``name`` may be a relative path, e.g. ``../gg-clone/gg-test`` for another team's split.
    """
    folder = data / name
    samples = Samples.load(folder, "cpu")
    paths = sorted(path for path in folder.iterdir() if _SHARD_NAME.fullmatch(path.name))
    with np.load(paths[0]) as first:
        row_keys = _EXTRA_ROWS + tuple(key for key in _OPTIONAL_ROWS if key in first.files)
    rows: dict[str, list[np.ndarray]] = {key: [] for key in row_keys}
    games: dict[str, list[np.ndarray]] = {key: [] for key in _EXTRA_GAMES}
    for path in paths:
        with np.load(path) as shard:
            for key in row_keys:
                rows[key].append(shard[key])
            for key in _EXTRA_GAMES:
                games[key].append(shard[key])
    merged_rows = {key: np.concatenate(chunks) for key, chunks in rows.items()}
    if len(merged_rows["target"]) != len(samples):
        raise ValueError(f"{name}: extras do not line up with the samples")
    tensors = samples.tensors
    merged_rows.update(
        ply=tensors["ply"].numpy().astype(np.int64),
        game=tensors["game"].numpy().astype(np.int64),
        color=tensors["color"].numpy().astype(np.int64),
        result=tensors["result"].numpy().astype(np.int64),
        move_loses=tensors["move_loses"].numpy().astype(bool),
        material=material_balance(tensors["board"].numpy()),
    )
    return Split(samples, merged_rows, {key: np.concatenate(chunks) for key, chunks in games.items()})


def load_model(checkpoint: Path, device: torch.device) -> FogNet:
    """A FogNet with a checkpoint's weights, in evaluation mode.

    The base checkpoint predates the hang head, so that head (and only that one) may be absent;
    ``model.absent`` lists the parameter names the checkpoint did not provide.  They stay at their
    random initial values and must be neither trained nor saved (``load_net`` treats a checkpoint
    that has them as one whose hang head can be trusted).
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    model = FogNet(channels=int(config.get("channels", 128)), blocks=int(config.get("blocks", 10)))
    missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    if unexpected or any(not name.startswith(HANG_HEAD) for name in missing):
        raise ValueError(f"checkpoint does not fit the network: missing={missing}, unexpected={unexpected}")
    model.absent = tuple(missing)
    return model.to(device).eval()


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device) for name, tensor in batch.items()}


def played_rank(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """How many legal moves the network scores above the move played, the way the bot scores moves.

    As in ``sprint.bot.net_bot.move_scores``: a move's score is its from-to policy logit, plus the
    log-probability of its piece under the promotion head when it is a promotion (each of the
    four promotions to a square is a separate legal move).  Returns (rank, masked from-to
    cross-entropy); rank 0 means the network's top move is the move played.
    """
    legal = batch["legal"]
    logits = out["policy"].float()
    size = logits.shape[0]
    rows = torch.arange(size, device=logits.device)
    move_from = batch["move_from"].to(torch.int64)
    move_to = batch["move_to"].to(torch.int64)
    played = move_from * 64 + move_to
    promo_code = batch["promo"].to(torch.int64)
    promo_logp = nnf.log_softmax(out["promo"].float(), dim=1)  # (batch, 4, 64) by destination square
    played_score = logits[rows, played] + torch.where(
        promo_code > 0, promo_logp[rows, (promo_code - 1).clamp(min=0), move_to], torch.zeros_like(logits[:, 0]))

    # From-to pairs that are promotions: an own pawn on the seventh rank (canonical squares 48..55).
    own_pawn = batch["obs"][:, -1, 48:56].to(torch.int64) == F.OBS_OWN  # (batch, 8)
    promoting = torch.zeros(size, 64, dtype=torch.bool, device=logits.device)
    promoting[:, 48:56] = own_pawn
    promoting = promoting.unsqueeze(2).expand(size, 64, 64).reshape(size, 4096) & legal
    plain = legal & ~promoting
    threshold = played_score.unsqueeze(1)
    rank = ((logits > threshold) & plain).sum(dim=1)
    if bool(promoting.any()):
        by_piece = logits.unsqueeze(1) + promo_logp.repeat(1, 1, 64)  # index from*64+to -> promo_logp[..., to]
        rank = rank + ((by_piece > threshold.unsqueeze(1)) & promoting.unsqueeze(1)).sum(dim=(1, 2))
    cross_entropy = nnf.cross_entropy(logits.masked_fill(~legal, float("-inf")), played, reduction="none")
    return rank, cross_entropy


@torch.no_grad()
def rank_rows(model: FogNet, samples: Samples, rows: np.ndarray, device: torch.device,
              batch_size: int = 1024) -> dict[str, np.ndarray]:
    """Per decision: rank of the move played (bot-style), from-to cross-entropy, and the top from-to index."""
    model.eval()
    ranks, losses, tops = [], [], []
    index = torch.from_numpy(np.asarray(rows, dtype=np.int64))
    for start in range(0, len(index), batch_size):
        batch = to_device(samples.batch(index[start:start + batch_size]), device)
        out = model(build_planes(batch))
        rank, loss = played_rank(out, batch)
        top = out["policy"].float().masked_fill(~batch["legal"], float("-inf")).argmax(dim=1)
        ranks.append(rank.cpu().numpy())
        losses.append(loss.cpu().numpy())
        tops.append(top.cpu().numpy())
    return {"rank": np.concatenate(ranks), "ce": np.concatenate(losses), "top": np.concatenate(tops)}


def accuracy(rank: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int]:
    """Top-1 and top-3 of the decisions selected by ``mask`` (all when None), with the count."""
    chosen = rank if mask is None else rank[mask]
    if len(chosen) == 0:
        return {"n": 0, "top1": float("nan"), "top3": float("nan")}
    return {"n": int(len(chosen)), "top1": float((chosen == 0).mean()), "top3": float((chosen < 3).mean())}


def game_bootstrap(values: np.ndarray, game: np.ndarray, draws: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for the mean of ``values``, resampling whole games (decisions in a game are not independent)."""
    _, inverse = np.unique(game, return_inverse=True)
    sums = np.bincount(inverse, weights=values.astype(np.float64))
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def lean_losses(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The losses of ``sprint.train.model.compute_losses`` with every decision's move weighted one.

    Same formulas, copied here without that function's metrics: those index with boolean masks,
    whose result sizes change every batch, and on MPS each new size costs a graph compilation
    (about 1.5 s a step).  The hang head is left out: the base checkpoint does not have one.
    Also returns a few fixed-shape counts (numerator, denominator pairs) to track the other heads.
    """
    rows = torch.arange(batch["result"].shape[0], device=batch["result"].device)
    move_to = batch["move_to"].to(torch.int64)
    played = batch["move_from"].to(torch.int64) * 64 + move_to
    legal = batch["legal"]
    policy = nnf.cross_entropy(out["policy"].float().masked_fill(~legal, float("-inf")), played)

    result = batch["result"].to(torch.int64)
    value = nnf.cross_entropy(out["value"].float(), result)

    board = batch["board"].to(torch.int64)
    enemy_type = torch.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + 1, torch.zeros_like(board))
    hidden = batch["obs"][:, -1] == F.OBS_UNKNOWN
    belief_logits = out["belief"].float()
    belief_each = nnf.cross_entropy(belief_logits, enemy_type, reduction="none")
    belief = (belief_each * hidden).sum() / hidden.sum().clamp(min=1)

    danger_logits = out["danger"].float()
    danger = nnf.binary_cross_entropy_with_logits(danger_logits, batch["danger"].to(torch.float32))
    check = nnf.binary_cross_entropy_with_logits(out["check"].float(), batch["in_check"].to(torch.float32))

    promo_code = batch["promo"].to(torch.int64)
    promoting = promo_code > 0
    promo_logits = out["promo"].float()[rows, :, move_to]
    promo_each = nnf.cross_entropy(promo_logits, (promo_code - 1).clamp(min=0), reduction="none")
    promo = (promo_each * promoting).sum() / promoting.sum().clamp(min=1)

    losing = batch["loses"] & legal
    risk_logits = out["risk"].float()
    risk_each = nnf.binary_cross_entropy_with_logits(risk_logits, losing.to(torch.float32), reduction="none")
    risk = (risk_each * legal).sum() / legal.sum().clamp(min=1)

    losses = {"policy": policy, "value": value, "belief": belief, "danger": danger, "check": check,
              "promo": promo, "risk": risk}
    with torch.no_grad():
        guess = belief_logits.argmax(dim=1)
        hidden_enemy = hidden & (enemy_type > 0)
        flagged = (risk_logits > 0) & legal
        counts = {
            "value_acc": torch.stack([(out["value"].argmax(dim=1) == result).sum(), torch.tensor(len(rows), device=rows.device)]),
            "belief_hidden_acc": torch.stack([((guess == enemy_type) & hidden).sum(), hidden.sum()]),
            "belief_enemy_recall": torch.stack([((guess == enemy_type) & hidden_enemy).sum(), hidden_enemy.sum()]),
            "risk_recall": torch.stack([(flagged & losing).sum(), losing.sum()]),
            "risk_precision": torch.stack([(flagged & losing).sum(), flagged.sum()]),
            "danger_acc": torch.stack([((danger_logits > 0) == batch["danger"]).sum(),
                                       torch.tensor(danger_logits.numel(), device=rows.device)]),
        }
    return losses, counts
