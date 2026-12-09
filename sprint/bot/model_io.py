"""Load a trained FogNet and run it on one live decision."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from sprint.train.model import HANG_HEAD, OPTIONAL_HEADS, RISK_HEAD, TRUTH_HEAD, FogNet, build_planes


def load_net(checkpoint: Path) -> FogNet:
    """Rebuild the network a checkpoint was trained with, in evaluation mode on the CPU."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved.get("config", {})
    model = FogNet(channels=int(config.get("channels", 128)), blocks=int(config.get("blocks", 10)))
    # strict=False: older checkpoints may predate heads the bot can do without.
    missing, unexpected = model.load_state_dict(saved["model"], strict=False)
    if unexpected or any(not name.startswith(OPTIONAL_HEADS) for name in missing):
        raise ValueError(f"checkpoint does not fit the network: missing={missing}, unexpected={unexpected}")
    model.has_risk = not any(name.startswith(RISK_HEAD) for name in missing)
    model.has_hang = not any(name.startswith(HANG_HEAD) for name in missing)
    model.has_truth = not any(name.startswith(TRUTH_HEAD) for name in missing)
    return model.eval()


@torch.no_grad()
def predict(model: FogNet, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Network outputs for one decision (inputs from ``LiveEncoder.inputs``), as probabilities.

    ``policy`` are raw from-to logits (4096); mask them with the legal moves before use.
    ``risk`` (4096, same indexing) is the chance that a move leaves this side's king
    capturable, and ``hang`` the share of 1000 centipawns the reply to a move is expected
    to win by captures; each is absent when the checkpoint was trained without that head.
    ``truth`` (4096, same indexing) is the win probability a chess engine would give the mover
    after each move on the true board, which this side was never shown; also absent without its head.
    """
    batch = {name: torch.from_numpy(np.ascontiguousarray(values)) for name, values in inputs.items()}
    out = model(build_planes(batch))
    risk = {"risk": torch.sigmoid(out["risk"][0]).numpy()} if getattr(model, "has_risk", False) else {}
    hang = {"hang": torch.sigmoid(out["hang"][0]).numpy()} if getattr(model, "has_hang", False) else {}
    truth = {"truth": torch.sigmoid(out["truth"][0]).numpy()} if getattr(model, "has_truth", False) else {}
    return {
        **risk,
        **hang,
        **truth,
        "policy": out["policy"][0].numpy(),
        "promo": out["promo"][0].numpy(),  # (4, 64): queen, rook, bishop, knight by destination square
        "value": torch.softmax(out["value"][0], dim=0).numpy(),  # loss, draw, win
        "belief": torch.softmax(out["belief"][0], dim=0).numpy(),  # (7, 64): none, enemy pawn..king
        "danger": torch.sigmoid(out["danger"][0]).numpy(),
        "check": float(torch.sigmoid(out["check"][0])),
    }
