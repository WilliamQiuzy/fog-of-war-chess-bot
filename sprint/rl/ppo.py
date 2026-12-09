"""The update: advantages from a full-board critic, a clipped policy step held near an anchor policy.

Rewards are the game's result on a seat's last decision and nothing before it, undiscounted.  The
policy loss is PPO's clipped surrogate plus ``magnet`` times the KL divergence from the anchor
(magnetic mirror descent's pull towards a reference policy; with a uniform reference it would be
an entropy bonus) minus a small entropy bonus.  The anchor is the imitation policy the run started
from, unless the learner moves it (``--anchor-every``: the anchor becomes the current policy at
intervals, so that the pull limits how fast the policy moves rather than how far).  Batch-norm
statistics stay frozen in the policy network so that the actors and the learner compute the same
function.

The policy that learns is the network's move distribution at ``temperature`` (below 1: sharper
than the imitation policy as trained), so that games are decided by its preferred moves rather
than by the tail of its distribution; the reference policy is taken at the same temperature.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from sprint.rl.critic import BoardCritic, critic_planes
from sprint.rl.moves import entropy_and_divergence, move_log_probs
from sprint.rl.rollout import INPUT_FIELDS
from sprint.train.model import FogNet, build_planes

KL_STOP = 1.5  # an update ends once the policy has moved this many target_kl since the update began
POLICY_FIELDS = (*INPUT_FIELDS, "mv_index", "mv_promo", "mv_count", "action", "logp")
CRITIC_FIELDS = ("board", "extras", "kind")


@dataclass(frozen=True)
class PPOSettings:
    clip: float = 0.2
    magnet: float = 0.05  # weight of KL(policy || anchor policy)
    entropy: float = 0.01
    lam: float = 0.95
    minibatch: int = 4096
    epochs: int = 1
    target_kl: float = 0.03
    grad_clip: float = 1.0
    temperature: float = 0.5  # of the learning policy (and of the reference it is held near)


def advantages(reward: np.ndarray, done: np.ndarray, value: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimates and value targets over chains laid end to end (no discount).

    ``done`` marks the last row of each chain; the value after it is zero.
    """
    if len(done) == 0 or not done[-1]:
        raise ValueError("rows must end with the last decision of a game")
    rewards, ends, values = reward.tolist(), done.tolist(), value.tolist()
    estimate = [0.0] * len(rewards)
    running = following = 0.0
    for row in range(len(rewards) - 1, -1, -1):
        if ends[row]:
            running = following = 0.0
        running = rewards[row] + following - values[row] + lam * running
        estimate[row] = running
        following = values[row]
    advantage = np.asarray(estimate, dtype=np.float32)
    return advantage, advantage + value.astype(np.float32)


def use_amp(device: torch.device) -> bool:
    return device.type == "cuda"


def policy_planes(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    planes = build_planes({name: batch[name] for name in INPUT_FIELDS})
    return planes.contiguous(memory_format=torch.channels_last) if planes.is_cuda else planes


def policy_heads(model: FogNet, planes: torch.Tensor) -> dict[str, torch.Tensor]:
    """Only what move selection needs: the tower in half precision on a GPU, the two heads in full."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp(planes.device)):
        trunk = model.tower(model.stem(planes))
    trunk = trunk.float()
    origin = model.policy_from(trunk).flatten(2)
    target = model.policy_to(trunk).flatten(2)
    policy = torch.einsum("bdf,bdt->bft", origin, target) * model.policy_scale
    return {"policy": policy.reshape(trunk.shape[0], 4096), "promo": model.promo(trunk).flatten(2)}


def policy_log_probs(model: FogNet, batch: dict[str, torch.Tensor], temperature: float) -> torch.Tensor:
    """Log-probabilities over each row's legal moves at ``temperature`` (see ``move_log_probs``)."""
    return move_log_probs(policy_heads(model, policy_planes(batch)), batch["mv_index"], batch["mv_promo"],
                          batch["mv_count"], temperature)


def critic_values(critic: BoardCritic, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    planes = critic_planes(batch["board"], batch["extras"], batch["kind"])
    if planes.is_cuda:
        planes = planes.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp(planes.device)):
        return critic(planes)


def take(data: dict[str, torch.Tensor], rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """The policy update's fields of the chosen rows."""
    return {name: data[name][rows] for name in POLICY_FIELDS}


@torch.no_grad()
def evaluate_values(critic: BoardCritic, data: dict[str, torch.Tensor], chunk: int = 16384) -> torch.Tensor:
    """The critic's value of every row, in evaluation mode."""
    critic.eval()
    size = data["board"].shape[0]
    parts = [critic_values(critic, {name: data[name][start:start + chunk] for name in CRITIC_FIELDS})
             for start in range(0, size, chunk)]
    return torch.cat(parts).float()


def policy_update(model: FogNet, reference: FogNet, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                  data: dict[str, torch.Tensor], advantage: torch.Tensor, settings: PPOSettings,
                  generator: torch.Generator, imitation: FogNet | None = None) -> dict[str, float]:
    """Clipped policy-gradient epochs over ``data``; returns averages over the minibatches taken.

    ``reference`` is the anchor the policy is held near (``to_anchor``).  With an ``imitation``
    network that is not the anchor, ``to_imitation`` is the policy's divergence from it on the
    update's first minibatch, before any step; without one the anchor is the imitation policy.
    """
    model.eval()  # frozen batch-norm statistics; the weights still learn
    reference.eval()
    if imitation is not None:
        imitation.eval()
    drift: float | None = None  # divergence from the imitation policy as the update begins
    size = advantage.shape[0]
    scaled = (advantage - advantage.mean()) / advantage.std().clamp(min=1e-6)
    totals: dict[str, float] = {}
    steps, stopped = 0, False
    stale: float | None = None  # how far the rows' acting policies already were from the model at the start
    for _ in range(settings.epochs):
        order = torch.randperm(size, generator=generator).to(advantage.device)
        for start in range(0, size, settings.minibatch):
            rows = order[start:start + settings.minibatch]
            batch = take(data, rows)
            log_probs = policy_log_probs(model, batch, settings.temperature)
            with torch.no_grad():
                anchor = policy_log_probs(reference, batch, settings.temperature)
                if imitation is not None and drift is None:
                    origin = policy_log_probs(imitation, batch, settings.temperature)
                    drift = float(entropy_and_divergence(log_probs.detach(), origin)[1].mean())
            chosen = log_probs.gather(1, batch["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
            ratio = (chosen - batch["logp"]).exp()
            weight = scaled[rows]
            surrogate = torch.minimum(ratio * weight, ratio.clamp(1.0 - settings.clip, 1.0 + settings.clip) * weight)
            entropy, divergence = entropy_and_divergence(log_probs, anchor)
            loss = -surrogate.mean() + settings.magnet * divergence.mean() - settings.entropy * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                moved = float((batch["logp"] - chosen).mean())
                values = {"loss": float(loss.detach()), "surrogate": float(surrogate.mean()),
                          "entropy": float(entropy.mean()),
                          "to_anchor": float(divergence.mean()), "moved": moved, "grad_norm": float(norm),
                          "clipped": float(((ratio - 1.0).abs() > settings.clip).float().mean())}
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value
            steps += 1
            stale = moved if stale is None else stale
            if moved - stale > KL_STOP * settings.target_kl:
                stopped = True
                break
        if stopped:
            break
    averages = {name: total / max(1, steps) for name, total in totals.items()}
    return {**averages, "to_imitation": averages.get("to_anchor", 0.0) if drift is None else drift,
            "steps": float(steps), "stopped": float(stopped), "stale": 0.0 if stale is None else stale}


def critic_update(critic: BoardCritic, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler,
                  data: dict[str, torch.Tensor], target: torch.Tensor, minibatch: int, epochs: int,
                  generator: torch.Generator) -> dict[str, float]:
    """Regress the critic on the value targets; returns the mean squared error over the minibatches."""
    critic.train()
    size = target.shape[0]
    total, steps = 0.0, 0
    for _ in range(epochs):
        order = torch.randperm(size, generator=generator).to(target.device)
        for start in range(0, size, minibatch):
            rows = order[start:start + minibatch]
            if len(rows) < 2:  # batch norm cannot take a batch of one
                continue
            value = critic_values(critic, {name: data[name][rows] for name in CRITIC_FIELDS})
            loss = ((value.float() - target[rows]) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
            steps += 1
    return {"value_loss": total / max(1, steps), "value_steps": float(steps)}


def explained_variance(value: torch.Tensor, target: torch.Tensor) -> float:
    """1 - Var(target - value) / Var(target): 1 is a perfect critic, 0 no better than a constant."""
    spread = float(target.var())
    return float("nan") if spread <= 0.0 else 1.0 - float((target - value).var()) / spread
