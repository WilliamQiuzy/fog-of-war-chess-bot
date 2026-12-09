"""Training samples as tensors that live entirely on the training device.

The whole dataset is small enough (under 1 KB per decision) to sit on the GPU,
so batches are plain index selections with no data-loader workers.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sprint.data.features import FEATURE_VERSION, HANG_FULL, HANG_STEP, TRUTH_STEPS, TRUTH_UNKNOWN

LOG = logging.getLogger(__name__)
_SHARD_NAME = re.compile(r"ds-\d{5}\.npz")

_FEATURES = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured",
             "clock", "ply")
_LABELS = ("move_from", "move_to", "promo", "result", "board", "in_check", "move_loses", "danger")
_META = ("game", "team", "opp", "color")
_PER_SAMPLE = _FEATURES + _LABELS + _META
UNKNOWN_TEAM_RATING = 1500.0


@dataclass(frozen=True)
class Samples:
    """Per-decision tensors plus the legal-move lists in CSR form."""

    tensors: dict[str, torch.Tensor]
    legal_flat: torch.Tensor
    legal_loses: torch.Tensor  # per entry of legal_flat: the move leaves the mover's king capturable
    legal_hang: torch.Tensor   # per entry: what the reply can win by captures, in steps of HANG_STEP centipawns
    legal_ptr: torch.Tensor
    # Optional, per entry of legal_flat: the mover's win probability after the move as an engine rates the true
    # board, in steps of 1 / TRUTH_STEPS (TRUTH_UNKNOWN: not judged).  None when the shards carry no such labels.
    legal_truth: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.tensors["ply"].shape[0])

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray], device: str | torch.device) -> Samples:
        tensors = {}
        for name in _PER_SAMPLE:
            array = arrays[name]
            if array.dtype == np.uint16:  # torch has no uint16 on every backend
                array = array.astype(np.int32)
            tensors[name] = torch.from_numpy(np.ascontiguousarray(array)).to(device)
        truth = arrays.get("legal_truth")
        if truth is not None:
            truth = np.ascontiguousarray(truth, dtype=np.uint8)
            if truth.shape != arrays["legal_flat"].shape:
                raise ValueError(f"legal_truth has {truth.shape} entries, legal_flat {arrays['legal_flat'].shape}")
            if ((truth > TRUTH_STEPS) & (truth != TRUTH_UNKNOWN)).any():
                raise ValueError(f"legal_truth holds bytes that are neither a step (0..{TRUTH_STEPS}) nor {TRUTH_UNKNOWN}")
        return cls(
            tensors=tensors,
            legal_flat=torch.from_numpy(arrays["legal_flat"].astype(np.int16)).to(device),
            legal_loses=torch.from_numpy(np.ascontiguousarray(arrays["legal_loses"], dtype=bool)).to(device),
            legal_hang=torch.from_numpy(np.ascontiguousarray(arrays["legal_hang"], dtype=np.uint8)).to(device),
            legal_ptr=torch.from_numpy(arrays["legal_ptr"].astype(np.int64)).to(device),
            legal_truth=None if truth is None else torch.from_numpy(truth).to(device),
        )

    @classmethod
    def load(cls, directory: Path, device: str | torch.device, limit: int | None = None) -> Samples:
        """Concatenate every finished ``ds-NNNNN.npz`` shard in ``directory``."""
        paths = sorted(path for path in directory.iterdir() if _SHARD_NAME.fullmatch(path.name))[:limit]
        if not paths:
            raise FileNotFoundError(f"no ds-NNNNN.npz shards in {directory}")
        parts: dict[str, list[np.ndarray]] = {name: [] for name in (*_PER_SAMPLE, "legal_flat", "legal_loses", "legal_hang")}
        pointer_chunks = [np.zeros(1, dtype=np.int64)]
        truth_parts: list[np.ndarray] = []  # kept only when every shard has them
        unlabelled: list[str] = []
        offset = 0
        for path in paths:
            with np.load(path) as shard:
                version = int(shard["feature_version"]) if "feature_version" in shard.files else None
                if version != FEATURE_VERSION:
                    raise ValueError(
                        f"{path.name} has feature version {version}, expected {FEATURE_VERSION}; rebuild the dataset"
                    )
                for name in parts:
                    parts[name].append(shard[name])
                if "legal_truth" in shard.files:
                    if shard["legal_truth"].shape != shard["legal_flat"].shape:  # two such shards could cancel out in the sum
                        raise ValueError(f"{path.name}: legal_truth has {shard['legal_truth'].shape} entries,"
                                         f" legal_flat {shard['legal_flat'].shape}")
                    truth_parts.append(shard["legal_truth"])
                else:
                    unlabelled.append(path.name)
                if truth_parts and unlabelled:
                    raise ValueError(f"{unlabelled[0]} has no legal_truth while other shards do; label every shard or none")
                pointers = shard["legal_ptr"].astype(np.int64)
            pointer_chunks.append(pointers[1:] + offset)
            offset += int(pointers[-1])
        merged = {name: np.concatenate(chunks) for name, chunks in parts.items()}
        merged["legal_ptr"] = np.concatenate(pointer_chunks)
        if truth_parts:
            merged["legal_truth"] = np.concatenate(truth_parts)
        LOG.info("loaded %d samples from %d shards", len(merged["ply"]), len(paths))
        return cls.from_arrays(merged, device)

    def batch(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        rows = rows.to(self.legal_ptr.device)
        batch = {name: tensor[rows] for name, tensor in self.tensors.items()}
        starts = self.legal_ptr[rows]
        counts = self.legal_ptr[rows + 1] - starts
        total = int(counts.sum())
        row_of = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), counts)
        first = torch.cumsum(counts, dim=0) - counts
        within = torch.arange(total, device=rows.device) - first[row_of]
        entries = starts[row_of] + within
        moves = self.legal_flat[entries].to(torch.int64)
        mask = torch.zeros(len(rows), 4096, dtype=torch.bool, device=rows.device)
        mask[row_of, moves] = True
        loses = torch.zeros(len(rows), 4096, dtype=torch.bool, device=rows.device)
        loses[row_of, moves] = self.legal_loses[entries]
        hang = torch.zeros(len(rows), 4096, dtype=torch.float32, device=rows.device)
        hang[row_of, moves] = (self.legal_hang[entries].to(torch.float32) * (HANG_STEP / HANG_FULL)).clamp(max=1.0)
        batch["legal"] = mask
        batch["loses"] = loses
        batch["hang"] = hang
        if self.legal_truth is not None:
            steps = self.legal_truth[entries]
            judged = steps != TRUTH_UNKNOWN
            known = torch.zeros(len(rows), 4096, dtype=torch.bool, device=rows.device)
            known[row_of, moves] = judged
            truth = torch.zeros(len(rows), 4096, dtype=torch.float32, device=rows.device)
            truth[row_of, moves] = torch.where(judged, steps.to(torch.float32) / TRUTH_STEPS, 0.0)
            batch["truth"] = truth
            batch["truth_known"] = known
        return batch


def split_by_game(game: torch.Tensor, holdout_every: int = 50) -> tuple[torch.Tensor, torch.Tensor]:
    """Row indices for training and validation; a game is never split across them."""
    mixed = game.to(torch.int64) & 0xFFFFFFFF
    for _ in range(2):  # integer finalizer: every input bit affects every output bit
        mixed = ((mixed ^ (mixed >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    mixed = mixed ^ (mixed >> 16)
    held_out = (mixed % holdout_every) == 0
    rows = torch.arange(len(game), device=game.device)
    return rows[~held_out], rows[held_out]


def policy_weights(batch: dict[str, torch.Tensor], team_rating: torch.Tensor, centre: float = 1800.0,
                   width: float = 100.0, by_result: tuple[float, float, float] = (0.5, 0.7, 1.0)) -> torch.Tensor:
    """How much each decision counts as a move to imitate.

    Moves that lost on the spot are not imitated at all; moves by stronger teams
    (a team rated ``centre`` counts half, ``width`` sets how sharply) and by the
    eventual winner (``by_result``: the mover lost, drew, won) count more.
    """
    team = batch["team"].to(torch.int64)
    rating = torch.where(
        team >= 0,
        team_rating.to(team.device)[team.clamp(min=0)],
        torch.full_like(team, UNKNOWN_TEAM_RATING, dtype=torch.float32),
    )
    strength = 0.1 + torch.sigmoid((rating - centre) / width)
    outcome = torch.tensor(list(by_result), device=team.device)[batch["result"].to(torch.int64)]
    return torch.where(batch["move_loses"], torch.zeros_like(strength), strength * outcome)


def load_team_ratings(teams_path: Path, leaderboard_path: Path) -> torch.Tensor:
    """Current Elo per team index (teams.json order); unknown teams get 1500."""
    teams: dict[str, int] = json.loads(teams_path.read_text())
    board = json.loads(leaderboard_path.read_text())
    by_id = {player["id"]: player.get("rating") for player in board["players"]}
    ratings = torch.full((max(teams.values(), default=-1) + 1,), UNKNOWN_TEAM_RATING)
    for player_id, index in teams.items():
        if by_id.get(player_id) is not None:
            ratings[index] = float(by_id[player_id])
    return ratings
