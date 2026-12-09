"""An actor's rows must be what the learner expects, and a whole small run must hold together."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.bot.model_io import load_net  # noqa: E402
from sprint.rl import actor, learner  # noqa: E402
from sprint.rl.kinds import KINDS  # noqa: E402
from sprint.rl.ppo import PPOSettings, policy_log_probs  # noqa: E402
from sprint.rl.rollout import load_shards, pending  # noqa: E402
from sprint.train.model import FogNet  # noqa: E402


@pytest.fixture()
def start(tmp_path: Path) -> Path:
    torch.manual_seed(0)
    path = tmp_path / "start.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
    return path


def _prepare(run: Path, start: Path) -> learner.Learner:
    (run / "policy").mkdir(parents=True)
    (run / "shards").mkdir()
    made = learner.Learner(start, torch.device("cpu"), PPOSettings(minibatch=64), lr=1e-3, critic_lr=1e-3,
                           warmup=1, seed=0)
    learner.save_atomically(run / "policy" / "imitation.pt", learner.policy_state(made.reference, made.config, 0))
    made.publish(run / "policy", snapshot=True)
    return made


def test_an_actor_writes_whole_games_with_the_log_probabilities_of_the_policy_that_played(
        tmp_path: Path, start: Path) -> None:
    run = tmp_path / "run"
    made = _prepare(run, start)
    config = actor.ActorConfig(run=str(run), worker=3, envs=6, seed=1, shard_rows=40, max_steps=70,
                               mix=(0.25, 0.25, 0.25, 0.25))
    worker = actor.Actor(config)
    assert set(worker.nets) == {"latest", "imitation", "snapshot-a", "snapshot-b"}
    worker.loop()
    paths = pending(run / "shards")
    assert paths and all(path.name.startswith("w003-") for path in paths)
    data = load_shards(paths)
    rows = len(data["action"])
    assert rows >= 40 and data["done"][-1]
    ends = data["done"].nonzero()[0]
    assert set(data["reward"][ends].tolist()) <= {-1.0, 0.0, 1.0} and not data["reward"][~data["done"]].any()
    assert (data["action"] >= 0).all() and (data["action"] < data["mv_count"]).all()
    assert set(data["kind"].tolist()) <= {0, 1, 2, 3} and len(set(data["g_kind"].tolist())) >= 3
    batch = {name: torch.from_numpy(values) for name, values in data.items()}
    with torch.no_grad():
        again = policy_log_probs(made.model.eval(), batch, config.temperature)
    played = again.gather(1, batch["action"].to(torch.int64).unsqueeze(1)).squeeze(1)
    assert torch.allclose(played, batch["logp"], atol=1e-4)

    before = made.version
    warm = made.iterate(data)  # the first iteration only trains the critic
    assert made.version == before and "entropy" not in warm and warm["value_steps"] > 0
    metrics = made.iterate(data)
    assert made.version == before + 1 and metrics["steps"] >= 1 and metrics["rows"] == rows
    stats = learner.game_statistics(data)
    assert stats["games"] == len(data["g_kind"]) and 0.0 <= stats["king_taken"] <= 1.0
    assert sum(stats[f"games_{name}"] for name in KINDS) == stats["games"]


def test_an_actor_picks_up_a_new_policy_and_stops_when_told(tmp_path: Path, start: Path) -> None:
    run = tmp_path / "run"
    made = _prepare(run, start)
    worker = actor.Actor(actor.ActorConfig(run=str(run), worker=0, envs=2, max_steps=3))
    assert worker.version == 0
    made.version = 5
    made.publish(run / "policy", snapshot=True)
    worker._sync()
    assert worker.version == 5
    assert json.loads((run / "policy" / "pool.json").read_text())["snapshots"] == ["snap-000000.pt", "snap-000005.pt"]
    (run / "STOP").touch()
    assert worker.stop_requested()
    worker.loop()  # returns at once
    assert worker.plies == 0


def _same(first: FogNet, second: FogNet) -> bool:
    return all(torch.equal(ours, theirs) for ours, theirs in zip(first.state_dict().values(),
                                                                 second.state_dict().values()))


def test_a_moving_anchor_becomes_the_policy_every_so_many_updates(tmp_path: Path, start: Path) -> None:
    run = tmp_path / "run"
    (run / "policy").mkdir(parents=True)
    (run / "shards").mkdir()

    def make() -> learner.Learner:
        return learner.Learner(start, torch.device("cpu"), PPOSettings(minibatch=64), lr=1e-3, critic_lr=1e-3,
                               warmup=0, seed=0, anchor_every=2)

    made = make()
    learner.save_atomically(run / "policy" / "imitation.pt", learner.policy_state(made.imitation, made.config, 0))
    made.publish(run / "policy", snapshot=True)
    actor.Actor(actor.ActorConfig(run=str(run), worker=0, envs=6, seed=1, shard_rows=40, max_steps=70)).loop()
    data = load_shards(pending(run / "shards"))

    first = made.iterate(data)
    assert made.version == 1 and first["anchor_version"] == 0 and _same(made.reference, made.imitation)
    second = made.iterate(data)  # the second update ends with the anchor taking the policy's place
    assert made.version == 2 and made.anchor_version == 2
    assert second["anchor_version"] == 0  # a row names the anchor its update was held to
    assert _same(made.reference, made.model) and not _same(made.reference, made.imitation)
    third = made.iterate(data)
    assert third["anchor_version"] == 2 and not _same(made.reference, made.model)  # the policy moves on alone
    assert third["to_imitation"] > 0.0 and third["to_anchor"] >= 0.0

    made.publish(run / "policy", snapshot=False)
    again = make()
    again.restore(run / "policy" / "state.pt")  # a resumed run keeps its anchor
    assert again.anchor_version == 2 and _same(again.reference, made.reference)
    assert _same(again.model, made.model) and _same(again.imitation, made.imitation)


def test_without_the_option_the_anchor_stays_at_the_start(tmp_path: Path, start: Path) -> None:
    run = tmp_path / "run"
    made = _prepare(run, start)
    actor.Actor(actor.ActorConfig(run=str(run), worker=0, envs=6, seed=1, shard_rows=40, max_steps=70)).loop()
    data = load_shards(pending(run / "shards"))
    made.iterate(data)  # critic only
    for _ in range(3):
        metrics = made.iterate(data)
        assert metrics["anchor_version"] == 0 and metrics["to_imitation"] == metrics["to_anchor"]
    assert _same(made.reference, made.imitation) and not _same(made.reference, made.model)


def test_a_run_can_start_from_a_later_policy_with_the_imitation_network_and_a_seeded_pool(
        tmp_path: Path, start: Path) -> None:
    def save(path: Path, seed: int) -> Path:
        torch.manual_seed(seed)
        torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
        return path

    def weights(path: Path) -> list[torch.Tensor]:
        return list(torch.load(path, map_location="cpu", weights_only=True)["model"].values())

    def equal(first: Path, second: Path) -> bool:
        return all(torch.equal(ours, theirs) for ours, theirs in zip(weights(first), weights(second)))

    later = save(tmp_path / "later.pt", 7)
    (tmp_path / "old").mkdir()
    seeds = [save(tmp_path / "old" / "snap-000010.pt", 8), save(tmp_path / "old" / "snap-000020.pt", 9)]
    run = tmp_path / "run"
    code = learner.main(["--run", str(run), "--start", str(later), "--imitation", str(start), "--anchor-every", "1",
                         "--seed-pool", *map(str, seeds), "--actors", "1", "--envs", "8", "--rows", "120",
                         "--shard-rows", "60", "--minibatch", "32", "--warmup", "1", "--snapshot-every", "1",
                         "--iterations", "3", "--hours", "0.05"])
    assert code == 0
    policy = run / "policy"
    pool = json.loads((policy / "pool.json").read_text())["snapshots"]
    assert pool == ["seed-snap-000010.pt", "seed-snap-000020.pt", "snap-000000.pt", "snap-000001.pt", "snap-000002.pt"]
    assert equal(policy / "imitation.pt", start)  # what the imitation opponent and the punisher play from
    assert equal(policy / "snap-000000.pt", later) and not equal(policy / "snap-000000.pt", start)
    assert equal(policy / "seed-snap-000010.pt", seeds[0]) and equal(policy / "seed-snap-000020.pt", seeds[1])
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["version"] for row in rows] == [0, 1, 2] and [row["anchor_version"] for row in rows] == [0, 0, 1]
    assert rows[1]["to_imitation"] > 0.0  # measured from the imitation network, not from the policy's own start
    with pytest.raises(ValueError):
        learner.seed_pool(policy, [seeds[0], seeds[0]])  # two seeds of one name
    wrong = tmp_path / "wrong.pt"  # weights that are not this network's must not pass for the imitation policy
    torch.save({"model": {"stem.weight": torch.zeros(1)}, "config": {"channels": 8, "blocks": 1}}, wrong)
    with pytest.raises((ValueError, RuntimeError)):
        learner.Learner(later, torch.device("cpu"), PPOSettings(minibatch=64), lr=1e-3, critic_lr=1e-3, warmup=1,
                        seed=0, imitation=wrong)


def test_the_learner_stops_waiting_when_no_actor_is_left(tmp_path: Path) -> None:
    far = 1e18  # no deadline
    assert learner.wait_for_rows(tmp_path, 10, tmp_path / "STOP", far, alive=lambda: 0) is None
    (tmp_path / "w000-0000000-r12.npz").touch()
    assert learner.wait_for_rows(tmp_path, 10, tmp_path / "STOP", far, alive=lambda: 0) == [
        tmp_path / "w000-0000000-r12.npz"]  # rows already written are still used
    (tmp_path / "STOP").touch()
    assert learner.wait_for_rows(tmp_path, 100, tmp_path / "STOP", far, alive=lambda: 3) is None


def test_cpu_lists_and_published_policies_read_back(tmp_path: Path, start: Path) -> None:
    assert learner.parse_cpus("0-3,8") == [0, 1, 2, 3, 8] and learner.parse_cpus(None) == []
    run = tmp_path / "run"
    _prepare(run, start)
    net = load_net(run / "policy" / "snap-000000.pt")  # the bots' own loader takes a snapshot as a checkpoint
    assert isinstance(net, FogNet) and not net.training


def test_a_small_run_trains_snapshots_and_names_its_last_policy(tmp_path: Path, start: Path) -> None:
    run = tmp_path / "run"
    code = learner.main(["--run", str(run), "--start", str(start), "--actors", "1", "--envs", "8", "--rows", "120",
                         "--shard-rows", "60", "--minibatch", "32", "--warmup", "1", "--snapshot-every", "1",
                         "--iterations", "3", "--hours", "0.05"])
    assert code == 0
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [1, 2, 3] and [row["version"] for row in rows] == [0, 1, 2]
    assert all(row["rows"] >= 120 and row["actors_alive"] == 1 for row in rows)
    pool = json.loads((run / "policy" / "pool.json").read_text())["snapshots"]
    assert pool == ["snap-000000.pt", "snap-000001.pt", "snap-000002.pt"]
    assert (run / "FINAL").read_text().strip() == "snap-000002.pt" and (run / "STOP").exists()
    with pytest.raises(SystemExit):
        learner.main(["--run", str(run), "--start", str(start)])  # a finished run is not overwritten
    assert np.isfinite([row["value_loss"] for row in rows]).all()
