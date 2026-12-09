"""Advantage arithmetic, the shard round trip, and an update that moves the policy the right way."""
from __future__ import annotations

from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.rl.critic import CRITIC_PLANES, BoardCritic, critic_planes  # noqa: E402
from sprint.rl.game import FogGame  # noqa: E402
from sprint.rl.moves import encode_moves, entropy_and_divergence  # noqa: E402
from sprint.rl.ppo import (PPOSettings, advantages, critic_update, evaluate_values, explained_variance,  # noqa: E402
                           policy_heads, policy_log_probs, policy_planes, policy_update)
from sprint.rl.rollout import RowBuffer, load_shards, make_row, pending, rows_in  # noqa: E402
from sprint.train.model import FogNet  # noqa: E402


def test_advantages_stop_at_the_end_of_each_chain() -> None:
    reward = np.asarray([0.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32)
    done = np.asarray([False, False, True, False, True])
    value = np.asarray([0.1, 0.2, 0.5, -0.3, -0.6], dtype=np.float32)
    advantage, target = advantages(reward, done, value, lam=0.5)
    last = 1.0 - 0.5
    middle = (0.5 - 0.2) + 0.5 * last
    first = (0.2 - 0.1) + 0.5 * middle
    second_last = -1.0 + 0.6
    second_first = (-0.6 + 0.3) + 0.5 * second_last
    assert advantage.tolist() == pytest.approx([first, middle, last, second_first, second_last])
    assert target.tolist() == pytest.approx((advantage + value).tolist())


def test_with_lambda_one_every_row_gets_the_result_minus_its_value() -> None:
    reward = np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    value = np.asarray([0.3, -0.2, 0.1], dtype=np.float32)
    advantage, target = advantages(reward, np.asarray([False, False, True]), value, lam=1.0)
    assert target.tolist() == pytest.approx([-1.0, -1.0, -1.0])
    assert advantage.tolist() == pytest.approx((-1.0 - value).tolist())


def test_rows_that_stop_mid_game_are_refused() -> None:
    with pytest.raises(ValueError):
        advantages(np.zeros(2, dtype=np.float32), np.asarray([True, False]), np.zeros(2, dtype=np.float32), 0.9)


def _play(buffer: RowBuffer, seed: int, plies: int, reward: float) -> int:
    """White's rows of a random game cut off after ``plies``; returns how many there are."""
    rng = np.random.default_rng(seed)
    game, rows = FogGame(), []
    for _ in range(plies):
        if game.result is not None:
            break
        decision = game.decision()
        action = int(rng.integers(len(decision.moves)))
        if decision.side == chess.WHITE:
            rows.append(make_row(decision, encode_moves(decision.moves, decision.side), action,
                                 float(-np.log(len(decision.moves))), kind=2, version=7))
        game.play(decision.moves[action])
    buffer.add_chain(rows, reward)
    buffer.add_game(2, reward, game.plies, False)
    return len(rows)


def test_shards_round_trip_and_keep_whole_chains(tmp_path: Path) -> None:
    first, second = RowBuffer(), RowBuffer()
    counts = [_play(first, 1, 14, 1.0), _play(first, 2, 10, -1.0), _play(second, 3, 12, 0.0)]
    assert counts == [7, 5, 6]
    assert first.flush(tmp_path, "w000-0000000").name == "w000-0000000-r12.npz" and len(first) == 0
    second.flush(tmp_path, "w001-0000000")
    assert first.flush(tmp_path, "w000-0000001") is None
    paths = pending(tmp_path)
    assert [rows_in(path) for path in paths] == [12, 6]
    (tmp_path / "w009-0000000-r5.npz").symlink_to(tmp_path / "taken-by-the-learner")  # listed, then gone
    assert pending(tmp_path) == paths
    (tmp_path / "w009-0000000-r5.npz").unlink()
    data = load_shards(paths)
    assert data["obs"].shape == (18, 8, 64) and data["board"].shape == (18, 64) and data["extras"].shape == (18, 6)
    assert data["mv_index"].shape == data["mv_promo"].shape and data["mv_index"].shape[0] == 18
    assert data["done"].nonzero()[0].tolist() == [6, 11, 17]
    assert data["reward"][[6, 11, 17]].tolist() == [1.0, -1.0, 0.0]
    assert (data["action"] < data["mv_count"]).all() and (data["version"] == 7).all()
    assert data["ply"].dtype == np.int32 and data["clock"].dtype == np.float32
    assert data["g_score"].tolist() == [1.0, -1.0, 0.0] and data["g_kind"].tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        load_shards([])


def _batch(count: int = 3) -> tuple[dict, dict]:
    buffer = RowBuffer()
    for seed in range(count):
        _play(buffer, seed, 16, 1.0 if seed % 2 else -1.0)
    arrays = buffer.arrays()
    return arrays, {name: torch.from_numpy(values) for name, values in arrays.items()}


def test_policy_heads_are_the_networks_own_policy_and_promotion_outputs() -> None:
    torch.manual_seed(0)
    model = FogNet(channels=8, blocks=1).eval()
    _, data = _batch()
    planes = policy_planes(data)
    full = model(planes)
    heads = policy_heads(model, planes)
    assert torch.allclose(heads["policy"], full["policy"], atol=1e-6)
    assert torch.allclose(heads["promo"], full["promo"], atol=1e-6)


def test_critic_planes_and_values_have_the_documented_shapes() -> None:
    _, data = _batch()
    planes = critic_planes(data["board"], data["extras"], data["kind"])
    assert planes.shape == (data["board"].shape[0], CRITIC_PLANES, 8, 8)
    pieces = planes[:, :12].sum(dim=(1, 2, 3))
    assert (pieces <= 32).all() and (pieces >= 28).all()  # one plane entry per piece still on the board
    assert planes[0, :12].sum(dim=0).flatten().tolist() == [1.0] * 16 + [0.0] * 32 + [1.0] * 16
    assert planes[:, -4:, 0, 0].tolist() == [[0.0, 0.0, 1.0, 0.0]] * planes.shape[0]  # every row faced kind 2
    values = evaluate_values(BoardCritic(channels=8, blocks=1), data, chunk=7)
    assert values.shape == (data["board"].shape[0],) and (values.abs() < 1).all()


def test_an_update_raises_the_chance_of_moves_with_positive_advantage() -> None:
    torch.manual_seed(1)
    model = FogNet(channels=8, blocks=1)
    reference = FogNet(channels=8, blocks=1)
    reference.load_state_dict(model.state_dict())
    arrays, data = _batch(6)
    with torch.no_grad():
        before = policy_log_probs(model.eval(), data, 1.0)
    chosen = before.gather(1, data["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
    data["logp"] = chosen.clone()
    advantage = torch.where(torch.arange(len(chosen)) % 2 == 0, 1.0, -1.0)
    settings = PPOSettings(minibatch=len(chosen), epochs=20, magnet=0.0, entropy=0.0, target_kl=1e9, temperature=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    metrics = policy_update(model, reference, optimizer, scaler, data, advantage, settings,
                            torch.Generator().manual_seed(0))
    with torch.no_grad():
        after = policy_log_probs(model, data, 1.0)
    after = after.gather(1, data["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
    assert metrics["steps"] == 20 and not metrics["stopped"]
    assert (after - chosen)[advantage > 0].mean() > 0.05 and (after - chosen)[advantage < 0].mean() < -0.05
    assert not model.training  # batch-norm statistics stay frozen


def test_the_pull_to_the_imitation_policy_holds_the_policy_back_and_a_large_step_stops_the_update() -> None:
    torch.manual_seed(2)
    arrays, data = _batch(6)
    moved = {}
    for magnet in (0.0, 5.0):
        model = FogNet(channels=8, blocks=1)
        torch.manual_seed(3)
        reference = FogNet(channels=8, blocks=1)
        model.load_state_dict(reference.state_dict())
        with torch.no_grad():
            start = policy_log_probs(model.eval(), data, 1.0)
        data["logp"] = start.gather(1, data["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
        advantage = torch.where(torch.arange(len(data["logp"])) % 2 == 0, 1.0, -1.0)
        settings = PPOSettings(minibatch=len(advantage), epochs=15, magnet=magnet, entropy=0.0, target_kl=1e9,
                               temperature=1.0)
        metrics = policy_update(model, reference, torch.optim.Adam(model.parameters(), lr=1e-3),
                                torch.amp.GradScaler("cpu", enabled=False), data, advantage, settings,
                                torch.Generator().manual_seed(0))
        moved[magnet] = metrics["to_imitation"]
    assert moved[5.0] < moved[0.0]
    tight = PPOSettings(minibatch=len(advantage), epochs=15, magnet=0.0, entropy=0.0, target_kl=1e-6, temperature=1.0)
    stopped = policy_update(model, reference, torch.optim.Adam(model.parameters(), lr=1e-2),
                            torch.amp.GradScaler("cpu", enabled=False), data, advantage, tight,
                            torch.Generator().manual_seed(0))
    assert stopped["stopped"] and stopped["steps"] < 15


def test_the_update_tells_the_distance_to_the_anchor_from_the_distance_to_the_imitation_policy() -> None:
    torch.manual_seed(5)
    _, data = _batch(6)
    imitation = FogNet(channels=8, blocks=1)
    model = FogNet(channels=8, blocks=1)  # a policy that has left the imitation policy behind ...
    anchor = FogNet(channels=8, blocks=1)
    anchor.load_state_dict(model.state_dict())  # ... and whose anchor has moved with it
    with torch.no_grad():
        start = policy_log_probs(model.eval(), data, 1.0)
        far = policy_log_probs(imitation.eval(), data, 1.0)
    data["logp"] = start.gather(1, data["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
    advantage = torch.where(torch.arange(len(data["logp"])) % 2 == 0, 1.0, -1.0)
    settings = PPOSettings(minibatch=len(advantage), epochs=1, magnet=0.05, entropy=0.0, target_kl=1e9, temperature=1.0)

    def update(**extra) -> dict[str, float]:
        return policy_update(model, anchor, torch.optim.Adam(model.parameters(), lr=1e-3),
                             torch.amp.GradScaler("cpu", enabled=False), data, advantage, settings,
                             torch.Generator().manual_seed(0), **extra)

    apart = update(imitation=imitation)  # one minibatch: both distances are those before the step
    assert apart["to_anchor"] == pytest.approx(0.0, abs=1e-6)
    assert apart["to_imitation"] == pytest.approx(float(entropy_and_divergence(start, far)[1].mean()), rel=1e-4)
    assert apart["to_imitation"] > 1e-5  # two networks, two policies: not the anchor's zero
    alone = update()  # no separate imitation network: the anchor is the imitation policy
    assert alone["to_imitation"] == alone["to_anchor"] > 0.0


def test_the_critic_learns_its_targets() -> None:
    torch.manual_seed(4)
    _, data = _batch(6)
    critic = BoardCritic(channels=8, blocks=1)
    target = torch.where(data["extras"][:, 5] > data["extras"][:, 5].median(), 0.8, -0.8)  # late plies good
    first = float(((evaluate_values(critic, data) - target) ** 2).mean())
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-3)
    metrics = critic_update(critic, optimizer, torch.amp.GradScaler("cpu", enabled=False), data, target,
                            minibatch=16, epochs=40, generator=torch.Generator().manual_seed(0))
    values = evaluate_values(critic, data)
    assert metrics["value_steps"] > 0 and float(((values - target) ** 2).mean()) < 0.5 * first
    assert explained_variance(values, target) > 0.5
    assert np.isnan(explained_variance(values, torch.zeros_like(target)))
