"""Training-side checks: tensors mean what the builder meant, and the net can learn."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.data import features as F  # noqa: E402
from sprint.data.build_dataset import _concatenate, build_all, encode_game, game_index_for  # noqa: E402
from sprint.data.replay_store import compact_record  # noqa: E402
from sprint.train import train as train_cli  # noqa: E402
from sprint.train.data import Samples, policy_weights, split_by_game  # noqa: E402
from sprint.train.model import LOSS_WEIGHTS, PLANES, TRUTH_HEAD, FogNet, build_planes, compute_losses  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "replay_68254aiz.json"
GAMES = Path(__file__).parent / "fixtures" / "games_small.jsonl"
HEADS = ("policy", "value", "belief", "danger", "check", "promo", "risk")
TEAMS = {"4c181de5ace742458d7a6f91d657e912": 0, "strongly-invisible": 1}


@pytest.fixture(scope="module")
def arrays() -> dict[str, np.ndarray]:
    record = compact_record(json.loads(FIXTURE.read_text()))
    return _concatenate([encode_game(record, game_index=0, teams=TEAMS)])


@pytest.fixture(scope="module")
def samples(arrays: dict[str, np.ndarray]) -> Samples:
    return Samples.from_arrays(arrays, device="cpu")


def test_planes_have_the_documented_layout(samples: Samples) -> None:
    batch = samples.batch(torch.arange(6))
    planes = build_planes(batch)
    assert planes.shape == (6, PLANES, 8, 8)
    history = planes[:, : F.HISTORY * F.OBS_CLASSES].reshape(6, F.HISTORY, F.OBS_CLASSES, 8, 8)
    assert torch.equal(history.sum(dim=2), torch.ones(6, F.HISTORY, 8, 8))  # one class per square
    current = history[:, -1]
    king_plane = F.OBS_OWN + chess.KING - 1
    assert current[0, king_plane, 0, 4] == 1  # own king on e1 in canonical orientation
    assert current[1, king_plane, 0, 4] == 1  # ... for Black's first decision too
    assert history[0, 0, F.OBS_PAD].all()  # nothing was observed before the game
    assert torch.isfinite(planes).all() and planes.min() >= 0 and planes.max() <= 2.0


def test_legal_mask_matches_the_stored_move_lists(arrays: dict[str, np.ndarray], samples: Samples) -> None:
    rows = torch.tensor([0, 1, 17, 40, 92])
    mask = samples.batch(rows)["legal"]
    assert mask.shape == (5, 4096) and mask.dtype == torch.bool
    for position, row in enumerate(rows.tolist()):
        start, stop = arrays["legal_ptr"][row], arrays["legal_ptr"][row + 1]
        expected = set(arrays["legal_flat"][start:stop].tolist())
        assert set(torch.nonzero(mask[position]).flatten().tolist()) == expected


def test_losing_move_mask_matches_the_stored_labels(arrays: dict[str, np.ndarray], samples: Samples) -> None:
    rows = torch.tensor([0, 1, 17, 40, 92, len(samples) - 1])
    batch = samples.batch(rows)
    assert batch["loses"].shape == (len(rows), 4096) and batch["loses"].dtype == torch.bool
    assert not (batch["loses"] & ~batch["legal"]).any()
    for position, row in enumerate(rows.tolist()):
        start, stop = arrays["legal_ptr"][row], arrays["legal_ptr"][row + 1]
        expected = {int(index) for index, lost in zip(arrays["legal_flat"][start:stop],
                                                      arrays["legal_loses"][start:stop]) if lost}
        assert set(torch.nonzero(batch["loses"][position]).flatten().tolist()) == expected
    assert arrays["legal_loses"].any()


def test_material_at_risk_targets_match_the_stored_labels(arrays: dict[str, np.ndarray], samples: Samples) -> None:
    rows = torch.tensor([0, 1, 17, 40, 92, len(samples) - 1])
    batch = samples.batch(rows)
    assert batch["hang"].shape == (len(rows), 4096) and batch["hang"].dtype == torch.float32
    assert not (batch["hang"][~batch["legal"]] != 0).any() and float(batch["hang"].max()) <= 1.0
    for position, row in enumerate(rows.tolist()):
        start, stop = arrays["legal_ptr"][row], arrays["legal_ptr"][row + 1]
        for index, steps in zip(arrays["legal_flat"][start:stop], arrays["legal_hang"][start:stop]):
            expected = min(1.0, int(steps) * F.HANG_STEP / F.HANG_FULL)
            assert float(batch["hang"][position, int(index)]) == pytest.approx(expected)
    assert (arrays["legal_hang"] > 0).any()


def test_hang_head_is_scored_against_the_material_at_risk(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    out = _label_outputs(batch)
    weights = torch.ones(len(many))
    best, metrics = compute_losses(out, batch, weights)
    assert metrics["hang_error"] < 1e-4 and metrics["hang_mean"] > 0.0
    assert metrics["hang_costly_guess"] >= 0.3 and metrics["hang_free_guess"] < 1e-4
    worse, off = compute_losses({**out, "hang": out["hang"] + 2.0}, batch, weights)
    assert float(worse["hang"]) > float(best["hang"]) and off["hang_error"] > metrics["hang_error"]
    flipped, _ = compute_losses({**out, "hang": -out["hang"]}, batch, weights)
    assert float(flipped["hang"]) > 5.0
    for other in HEADS:  # and nothing else moves
        assert float(flipped[other]) == pytest.approx(float(best[other]))


def test_forward_shapes_and_masked_argmax_is_always_legal(samples: Samples) -> None:
    torch.manual_seed(0)
    model = FogNet(channels=16, blocks=1).eval()
    batch = samples.batch(torch.arange(len(samples)))
    with torch.no_grad():
        out = model(build_planes(batch))
    n = len(samples)
    assert out["policy"].shape == (n, 4096)
    assert out["value"].shape == (n, 3)
    assert out["belief"].shape == (n, 7, 64)
    assert out["check"].shape == (n,)
    assert out["danger"].shape == (n, 64)
    assert out["promo"].shape == (n, 4, 64)
    assert out["risk"].shape == (n, 4096)
    assert out["hang"].shape == (n, 4096)
    best = out["policy"].masked_fill(~batch["legal"], float("-inf")).argmax(dim=1)
    assert batch["legal"][torch.arange(n), best].all()


def test_policy_weights_ignore_blunders_and_favour_strong_winners(samples: Samples) -> None:
    ratings = torch.tensor([1500.0, 2000.0])  # team 0 (White here) weak, team 1 strong
    weights = policy_weights(samples.batch(torch.arange(len(samples))), ratings)
    batch = samples.batch(torch.arange(len(samples)))
    assert (weights[batch["move_loses"]] == 0).all()
    ok = ~batch["move_loses"]
    strong = weights[ok & (batch["team"] == 1)]
    weak = weights[ok & (batch["team"] == 0)]
    assert strong.min() > weak.max() > 0


def test_split_is_by_game_and_deterministic() -> None:
    game = torch.arange(20000).repeat_interleave(7)
    train, val = split_by_game(game, holdout_every=20)
    assert len(train) + len(val) == len(game)
    assert set(game[train].tolist()).isdisjoint(game[val].tolist())
    assert 0.04 < len(val) / len(game) < 0.06
    again = split_by_game(game, holdout_every=20)
    assert torch.equal(train, again[0]) and torch.equal(val, again[1])


def test_network_can_memorise_one_game(samples: Samples) -> None:
    torch.manual_seed(0)
    model = FogNet(channels=32, blocks=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = samples.batch(torch.arange(len(samples)))
    weights = torch.ones(len(samples))
    first = None
    for _ in range(80):
        losses, _ = compute_losses(model(build_planes(batch)), batch, weights)
        first = first if first is not None else float(losses["total"].detach())
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        losses, metrics = compute_losses(model(build_planes(batch)), batch, weights)
    assert float(losses["total"]) < 0.5 * first
    assert metrics["policy_top1"] > 0.8
    assert metrics["value_acc"] > 0.95


@pytest.fixture(scope="module")
def games() -> list[dict]:
    return [json.loads(line) for line in GAMES.read_text().splitlines()]


@pytest.fixture(scope="module")
def many(games: list[dict]) -> Samples:
    """All fixture games (en passant, castling, every promotion, every result) as one batch source."""
    encoded = [encode_game(rec, game_index_for(rec["id"]), teams={}) for rec in games]
    return Samples.from_arrays(_concatenate(encoded), device="cpu")


def _label_outputs(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Network outputs that state every label with certainty, and are wrong wherever no label applies."""
    n = batch["result"].shape[0]
    rows = torch.arange(n)
    move_to = batch["move_to"].long()
    policy = torch.full((n, 4096), -20.0)
    policy[rows, batch["move_from"].long() * 64 + move_to] = 20.0
    value = torch.full((n, 3), -20.0)
    value[rows, batch["result"].long()] = 20.0
    board = batch["board"].long()
    enemy_type = torch.where(board >= F.BOARD_ENEMY, board - F.BOARD_ENEMY + 1, torch.zeros_like(board))
    belief = torch.full((n, 7, 64), -20.0)
    belief.scatter_(1, enemy_type.unsqueeze(1), 20.0)
    hidden = batch["obs"][:, -1] == F.OBS_UNKNOWN
    belief = torch.where(hidden.unsqueeze(1), belief, -belief)  # visible squares must not be scored
    check = torch.where(batch["in_check"], 20.0, -20.0)
    danger = torch.where(batch["danger"], 20.0, -20.0)
    promo = torch.full((n, 4, 64), 20.0)  # every square except the destination says the opposite
    promoting = batch["promo"] > 0
    promo[rows, :, move_to] = -20.0
    promo[rows[promoting], batch["promo"].long()[promoting] - 1, move_to[promoting]] = 20.0
    risk = torch.where(batch["loses"], 20.0, -20.0)
    risk = torch.where(batch["legal"], risk, -risk)  # moves that are not legal must not be scored
    hang = torch.logit(batch["hang"].clamp(1e-6, 1 - 1e-6))  # a soft label: the best logits are the label's own
    return {"policy": policy, "value": value, "belief": belief, "danger": danger, "check": check, "promo": promo,
            "risk": risk, "hang": hang}


def test_every_head_is_scored_against_its_own_label(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    assert (batch["promo"] > 0).any() and batch["in_check"].any()
    out = _label_outputs(batch)
    weights = torch.ones(len(many))
    losses, metrics = compute_losses(out, batch, weights)
    for head in HEADS:
        assert float(losses[head]) < 1e-3, head
    for name in ("policy_top1", "value_acc", "belief_hidden_acc", "belief_enemy_recall", "danger_acc",
                 "danger_recall", "check_acc", "check_recall", "check_precision", "risk_recall", "risk_precision",
                 "risk_safe_pick", "risk_blunder_recall"):
        assert metrics[name] == pytest.approx(1.0), name

    for head in HEADS:  # and each loss reacts to its own head only
        broken, _ = compute_losses({**out, head: -out[head]}, batch, weights)
        assert float(broken[head]) > 5.0, head
        for other in HEADS:
            if other != head:
                assert float(broken[other]) < 1e-3, (head, other)


def test_plane_contents_beyond_the_history_block(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    planes = build_planes(batch).reshape(len(many), PLANES, 64)
    base = F.HISTORY * F.OBS_CLASSES
    for piece_type in range(1, 7):
        assert torch.equal(planes[:, base + piece_type - 1] == 1, batch["seen_type"] == piece_type)
    assert torch.allclose(planes[:, base + 6], batch["seen_age"] / 255)
    assert torch.allclose(planes[:, base + 7], batch["unseen_age"] / 255)
    assert torch.equal(planes[:, base + 8] == 1, batch["lost_now"])
    assert (batch["seen_age"] > 20).any()  # the age plane is exercised beyond small values
    for slot in range(8):
        square = batch["own_moves"][:, slot].long()
        plane = planes[:, base + 9 + slot]
        played = square < F.NO_SQUARE
        assert torch.equal(plane.sum(dim=1), played.float())
        assert (plane[played, square[played]] == 1).all()
    scalars = planes[:, base + 17:, 0]
    assert torch.equal(planes[:, base + 17:], scalars.unsqueeze(-1).expand(-1, -1, 64))  # constant planes
    rights = batch["rights"].long()
    assert ((rights == 1) | (rights == 2)).any()  # asymmetric rights occur, so swapped bits would show
    assert torch.equal(scalars[:, 0], (rights & 1).float())
    assert torch.equal(scalars[:, 1], (rights >> 1).float())
    assert torch.allclose(scalars[:, 2:7], batch["captured"] / 8)
    assert torch.allclose(scalars[:, 7], (batch["ply"] / 200).clamp(max=1.0))
    assert torch.allclose(scalars[:, 8], (batch["clock"] / 180).clamp(0, 2))
    assert scalars.shape[1] == 9


def test_policy_weights_order_outcomes_win_draw_loss() -> None:
    batch = {
        "team": torch.zeros(3, dtype=torch.int16),
        "result": torch.tensor([F.RESULT_LOSS, F.RESULT_DRAW, F.RESULT_WIN], dtype=torch.uint8),
        "move_loses": torch.zeros(3, dtype=torch.bool),
    }
    loss, draw, win = policy_weights(batch, torch.tensor([1900.0])).tolist()
    assert 0 < loss < draw < win


def test_split_holds_out_a_uniform_share_of_hashed_game_ids() -> None:
    ids = torch.tensor([game_index_for(f"{n:08x}") for n in range(4000)]).repeat_interleave(5)
    train, val = split_by_game(ids, holdout_every=20)
    held = set(ids[val].tolist())
    assert held.isdisjoint(ids[train].tolist())
    assert 0.035 < len(held) / 4000 < 0.065
    assert {game % 2 for game in held} == {0, 1}  # not only even ids


def _dataset(tmp_path: Path, games: list[dict]) -> Path:
    replays = tmp_path / "replays"
    replays.mkdir()
    for number, chunk in enumerate((games[0:4], games[4:7], games[7:9])):
        with gzip.open(replays / f"compact-{number:05d}.jsonl.gz", "wt", encoding="utf-8") as handle:
            handle.writelines(json.dumps(rec) + "\n" for rec in chunk)
    (replays / "index.jsonl").write_text("".join(json.dumps(rec) + "\n" for rec in games))
    out = tmp_path / "dataset"
    build_all(replays, out, workers=1, include_open=True)
    return out


def test_load_concatenates_shards_and_keeps_every_move_list_aligned(tmp_path: Path, games: list[dict]) -> None:
    out = _dataset(tmp_path, games)
    (out / "tmp-ds-00007.npz").write_bytes(b"half-written temp file")
    (out / "ds-00008.npz.tmp.npz").write_bytes(b"temp file from an older builder")
    samples = Samples.load(out, device="cpu")

    expected = [encode_game(rec, game_index_for(rec["id"]), teams={}) for rec in games]
    assert len(samples) == sum(len(enc["ply"]) for enc in expected)
    masks = samples.batch(torch.arange(len(samples)))["legal"]
    row = 0
    for enc in expected:
        for ply in range(len(enc["ply"])):
            want = set(enc["legal_flat"][enc["legal_ptr"][ply]:enc["legal_ptr"][ply + 1]].tolist())
            assert set(torch.nonzero(masks[row]).flatten().tolist()) == want, (row, ply)
            assert int(samples.tensors["move_to"][row]) == int(enc["move_to"][ply])
            row += 1


def test_load_refuses_shards_from_another_encoding(tmp_path: Path, games: list[dict]) -> None:
    out = _dataset(tmp_path, games)
    path = out / "ds-00001.npz"
    with np.load(path) as shard:
        arrays = {name: shard[name] for name in shard.files}
    arrays["feature_version"] = np.asarray(F.FEATURE_VERSION + 1)
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="feature version"):
        Samples.load(out, device="cpu")


def test_training_cli_runs_evaluates_and_resumes(tmp_path: Path, games: list[dict]) -> None:
    data, run = _dataset(tmp_path, games), tmp_path / "run"
    common = ["--data", str(data), "--out", str(run), "--channels", "8", "--blocks", "1", "--batch", "16",
              "--eval-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu", "--holdout-every", "3"]
    assert train_cli.main([*common, "--steps", "4"]) == 0
    first = torch.load(run / "ckpt-last.pt", weights_only=False)
    assert first["step"] == 4 and "optimizer" in first

    assert train_cli.main([*common, "--steps", "8", "--resume"]) == 0
    second = torch.load(run / "ckpt-last.pt", weights_only=False)
    assert second["step"] == 8
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows if row["split"] == "val"] == [2, 4, 6, 8]
    assert [row["step"] for row in rows if row["split"] == "train"] == list(range(1, 9))
    assert all(np.isfinite(row["loss_total"]) for row in rows)
    assert (run / "ckpt-best.pt").exists()


# ------------------------------------------------------------------ truth labels: what Stockfish says of each move on the true board


def _truth_labels(arrays: dict[str, np.ndarray], seed: int = 0) -> np.ndarray:
    """A label for every entry of legal_flat: random steps, about a third of them not judged."""
    rng = np.random.default_rng(seed)
    steps = rng.integers(0, F.TRUTH_STEPS + 1, size=len(arrays["legal_flat"])).astype(np.uint8)
    steps[rng.random(len(steps)) < 0.3] = F.TRUTH_UNKNOWN
    return steps


@pytest.fixture(scope="module")
def labelled(arrays: dict[str, np.ndarray]) -> Samples:
    return Samples.from_arrays({**arrays, "legal_truth": _truth_labels(arrays)}, device="cpu")


def _label_shards(directory: Path, names: list[str]) -> dict[str, np.ndarray]:
    """Give the named shards a legal_truth array (random, per shard); the labels by shard name."""
    labels = {}
    for name in names:
        with np.load(directory / name) as shard:
            arrays = {key: shard[key] for key in shard.files}
        labels[name] = _truth_labels(arrays, seed=len(labels))
        np.savez_compressed(directory / name, **arrays, legal_truth=labels[name])
    return labels


def test_truth_labels_reach_the_batch_with_a_known_mask(arrays: dict[str, np.ndarray], labelled: Samples) -> None:
    assert F.TRUTH_STEPS == 250 and F.TRUTH_UNKNOWN == 255
    assert labelled.legal_truth is not None and labelled.legal_truth.dtype == torch.uint8
    rows = torch.tensor([0, 1, 17, 40, 92, len(labelled) - 1])
    batch = labelled.batch(rows)
    assert batch["truth"].shape == (len(rows), 4096) and batch["truth"].dtype == torch.float32
    assert batch["truth_known"].shape == (len(rows), 4096) and batch["truth_known"].dtype == torch.bool
    assert not (batch["truth_known"] & ~batch["legal"]).any()  # only moves that exist are judged
    assert not (batch["truth"][~batch["truth_known"]] != 0).any() and float(batch["truth"].max()) <= 1.0
    for position, row in enumerate(rows.tolist()):
        start, stop = arrays["legal_ptr"][row], arrays["legal_ptr"][row + 1]
        for index, steps in zip(arrays["legal_flat"][start:stop], labelled.legal_truth[start:stop].tolist()):
            known = steps != F.TRUTH_UNKNOWN
            assert bool(batch["truth_known"][position, int(index)]) == known
            assert float(batch["truth"][position, int(index)]) == pytest.approx(steps / F.TRUTH_STEPS if known else 0.0)
    assert batch["truth_known"].any() and (batch["legal"] & ~batch["truth_known"]).any()  # both kinds are exercised
    assert (batch["truth"] > 0).any()


def test_without_truth_labels_the_batch_is_what_it_was(samples: Samples, labelled: Samples) -> None:
    batch = samples.batch(torch.arange(6))
    assert samples.legal_truth is None
    assert set(batch) == {*samples.tensors, "legal", "loses", "hang"}
    with_labels = labelled.batch(torch.arange(6))
    assert set(with_labels) == {*batch, "truth", "truth_known"}
    for name, tensor in batch.items():  # and the labels change nothing else
        assert torch.equal(tensor, with_labels[name]), name


def test_truth_labels_that_do_not_fit_the_move_lists_are_refused(arrays: dict[str, np.ndarray]) -> None:
    labels = _truth_labels(arrays)
    with pytest.raises(ValueError, match="legal_truth"):
        Samples.from_arrays({**arrays, "legal_truth": labels[:-1]}, device="cpu")
    for stray in (F.TRUTH_STEPS + 1, F.TRUTH_UNKNOWN - 1):  # a byte that is neither a step nor "not judged"
        broken = labels.copy()
        broken[7] = stray
        with pytest.raises(ValueError, match="legal_truth"):
            Samples.from_arrays({**arrays, "legal_truth": broken}, device="cpu")
    Samples.from_arrays({**arrays, "legal_truth": np.full(len(labels), F.TRUTH_UNKNOWN, dtype=np.uint8)}, device="cpu")


def test_load_keeps_truth_labels_when_every_shard_has_them(tmp_path: Path, games: list[dict]) -> None:
    out = _dataset(tmp_path, games)
    assert Samples.load(out, device="cpu").legal_truth is None  # none of them has it: nothing to keep
    labels = _label_shards(out, ["ds-00000.npz", "ds-00001.npz", "ds-00002.npz"])
    samples = Samples.load(out, device="cpu")
    assert samples.legal_truth is not None
    joined = np.concatenate([labels[name] for name in sorted(labels)])
    assert np.array_equal(samples.legal_truth.numpy(), joined) and len(joined) == len(samples.legal_flat)
    batch = samples.batch(torch.arange(len(samples)))  # every row: one known flag for each judged entry
    assert int(batch["truth_known"].sum()) == int((joined != F.TRUTH_UNKNOWN).sum()) > 0


def test_load_refuses_a_shard_whose_truth_labels_do_not_fit_its_own_move_lists(tmp_path: Path, games: list[dict]) -> None:
    """One label too many in a shard and one too few in the next would add up, and every label after would sit a place off."""
    out = _dataset(tmp_path, games)
    _label_shards(out, ["ds-00000.npz", "ds-00001.npz", "ds-00002.npz"])
    for name, change in (("ds-00000.npz", lambda labels: np.append(labels, np.uint8(0))), ("ds-00001.npz", lambda labels: labels[:-1])):
        with np.load(out / name) as shard:
            arrays = {key: shard[key] for key in shard.files}
        arrays["legal_truth"] = change(arrays["legal_truth"])
        np.savez_compressed(out / name, **arrays)
    with pytest.raises(ValueError, match=r"ds-00000\.npz"):
        Samples.load(out, device="cpu")


@pytest.mark.parametrize("lacking", ["ds-00000.npz", "ds-00001.npz", "ds-00002.npz"])
def test_load_refuses_shards_where_only_some_have_truth_labels(tmp_path: Path, games: list[dict], lacking: str) -> None:
    out = _dataset(tmp_path, games)
    _label_shards(out, [name for name in ("ds-00000.npz", "ds-00001.npz", "ds-00002.npz") if name != lacking])
    with pytest.raises(ValueError, match=lacking.replace(".", r"\.")) as refused:
        Samples.load(out, device="cpu")
    assert "legal_truth" in str(refused.value)
    assert [name for name in ("ds-00000.npz", "ds-00001.npz", "ds-00002.npz") if name in str(refused.value)] == [lacking]


def test_the_truth_head_is_formed_and_scaled_like_the_risk_head(samples: Samples) -> None:
    torch.manual_seed(0)
    model = FogNet(channels=16, blocks=1).eval()
    batch = samples.batch(torch.arange(len(samples)))
    with torch.no_grad():
        before = model(build_planes(batch))
        assert before["truth"].shape == (len(samples), 4096) and not torch.equal(before["truth"], before["risk"])
        model.truth_from.load_state_dict(model.risk_from.state_dict())
        model.truth_to.load_state_dict(model.risk_to.state_dict())
        after = model(build_planes(batch))
    assert torch.equal(after["truth"], after["risk"])  # the same einsum and the same scale
    assert LOSS_WEIGHTS["truth"] == 2.0


def test_the_optional_head_names_live_with_the_network_and_the_bot_still_finds_them() -> None:
    from sprint.bot import model_io
    from sprint.train import model as network

    assert network.TRUTH_HEAD == ("truth_from.", "truth_to.")
    assert network.RISK_HEAD == ("risk_from.", "risk_to.") and network.HANG_HEAD == ("hang_from.", "hang_to.")
    assert set(network.OPTIONAL_HEADS) == {"danger.", *network.RISK_HEAD, *network.HANG_HEAD, *network.TRUTH_HEAD}
    for name in ("RISK_HEAD", "HANG_HEAD", "TRUTH_HEAD", "OPTIONAL_HEADS"):
        assert getattr(model_io, name) is getattr(network, name), name
    parameters = [name for name, _ in FogNet(channels=8, blocks=1).named_parameters()]
    assert [name for name in parameters if name.startswith(network.TRUTH_HEAD)] == [
        f"{head}{kind}" for head in ("truth_from.", "truth_to.") for kind in ("weight", "bias")]


OLD_LOSS_WEIGHTS = {"policy": 1.0, "value": 1.0, "belief": 0.5, "danger": 0.5, "check": 0.2, "promo": 0.1, "risk": 1.0,
                    "hang": 1.0}


def _hard_truth(batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """The batch with 0/1 truth targets on about half of its legal moves, the logits that state them, the known mask."""
    generator = torch.Generator().manual_seed(3)
    known = batch["legal"] & (torch.rand(batch["legal"].shape, generator=generator) < 0.5)
    target = (torch.rand(batch["legal"].shape, generator=generator) < 0.5) & known
    sure = torch.where(target, 20.0, -20.0)
    return {**batch, "truth": target.to(torch.float32), "truth_known": known}, sure, known


def test_the_truth_loss_counts_known_entries_only_and_the_total_includes_it(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    out = _label_outputs(batch)
    labelled, sure, known = _hard_truth(batch)
    assert known.any() and (batch["legal"] & ~known).any()
    weights = torch.ones(len(many))
    right, metrics = compute_losses({**out, "truth": torch.where(known, sure, -sure)}, labelled, weights)  # wrong unjudged
    assert float(right["truth"]) < 1e-3 and metrics["truth_error"] < 1e-3
    wrong, _ = compute_losses({**out, "truth": torch.where(known, -sure, sure)}, labelled, weights)
    assert float(wrong["truth"]) == pytest.approx(20.0, abs=1e-3)  # 20 nats each, over the judged moves only
    nothing = {**labelled, "truth": torch.zeros_like(batch["hang"]), "truth_known": torch.zeros_like(known)}
    empty, _ = compute_losses({**out, "truth": sure}, nothing, weights)
    assert float(empty["truth"]) == 0.0 and torch.isfinite(empty["total"])
    plain, _ = compute_losses(out, batch, weights)
    assert float(wrong["total"]) == pytest.approx(float(plain["total"]) + 2.0 * float(wrong["truth"]), rel=1e-5)
    assert float(right["total"]) == pytest.approx(float(plain["total"]) + 2.0 * float(right["truth"]), rel=1e-5)
    for head in OLD_LOSS_WEIGHTS:  # and the other heads do not care
        assert float(wrong[head]) == pytest.approx(float(plain[head]))


def test_without_truth_labels_the_losses_and_the_total_are_what_they_were(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    out = _label_outputs(batch)
    weights = torch.ones(len(many))
    losses, metrics = compute_losses(out, batch, weights)
    assert set(losses) == {*OLD_LOSS_WEIGHTS, "total"} and not [name for name in metrics if name.startswith("truth")]
    assert float(losses["total"]) == pytest.approx(sum(weight * float(losses[head]) for head, weight in OLD_LOSS_WEIGHTS.items()))
    ignored, _ = compute_losses({**out, "truth": torch.zeros(len(many), 4096)}, batch, weights)  # an output nobody asked about
    assert set(ignored) == set(losses) and float(ignored["total"]) == float(losses["total"])


def test_truth_metrics_on_a_batch_where_the_answer_is_known(many: Samples) -> None:
    rows = torch.nonzero(many.batch(torch.arange(len(many)))["legal"].sum(dim=1) >= 3).flatten()[:5]
    batch = many.batch(rows)
    played = (batch["move_from"].long() * 64 + batch["move_to"].long()).tolist()
    other = [[int(m) for m in torch.nonzero(batch["legal"][row]).flatten() if int(m) != played[row]][:2] for row in range(5)]
    truth, known, guess = torch.zeros(5, 4096), torch.zeros(5, 4096, dtype=torch.bool), torch.full((5, 4096), 0.5)
    judged = [  # (row, move, what the true board says, what the head says)
        (0, played[0], 0.8, 0.6), (0, other[0][0], 0.2, 0.1), (0, other[0][1], 0.5, 0.9),  # head's pick is the 0.5 move
        (1, other[1][0], 0.9, 0.3), (1, played[1], 0.1, 0.7),  # head's pick is the move played, the worst one
        (2, other[2][0], 0.6, 0.8), (2, other[2][1], 0.4, 0.2),  # the move played is not judged
        (3, other[3][0], 0.7, 0.7),  # a single judged move: nothing to choose between
    ]
    for row, move, target, rated in judged:
        truth[row, move], known[row, move], guess[row, move] = target, True, rated
    guess[2, played[2]] = 0.99  # the head likes it most, but nobody knows: it cannot be "the known move it rates highest"
    out = {**_label_outputs(batch), "truth": torch.logit(guess)}
    losses, metrics = compute_losses(out, {**batch, "truth": truth, "truth_known": known}, torch.ones(5))
    assert torch.isfinite(losses["truth"]) and float(losses["truth"]) > 0.0
    assert metrics["truth_error"] == pytest.approx((0.2 + 0.1 + 0.4 + 0.6 + 0.6 + 0.2 + 0.2 + 0.0) / 8, abs=1e-6)
    assert metrics["truth_rows"] == pytest.approx(3 / 5)  # rows 0-2 have two judged moves or more
    assert metrics["truth_best"] == pytest.approx((0.8 + 0.9 + 0.6) / 3, abs=1e-6)
    assert metrics["truth_regret"] == pytest.approx((0.3 + 0.8 + 0.0) / 3, abs=1e-6)
    assert metrics["truth_played_regret"] == pytest.approx((0.0 + 0.8) / 2, abs=1e-6)  # row 2's played move is unjudged


def test_truth_metrics_are_nan_where_nothing_was_judged(many: Samples) -> None:
    batch = many.batch(torch.arange(len(many)))
    unjudged = {**batch, "truth": torch.zeros_like(batch["hang"]), "truth_known": torch.zeros_like(batch["legal"])}
    _, metrics = compute_losses({**_label_outputs(batch), "truth": torch.zeros(len(many), 4096)}, unjudged, torch.ones(len(many)))
    assert metrics["truth_rows"] == 0.0
    for name in ("truth_error", "truth_regret", "truth_played_regret", "truth_best"):
        assert math.isnan(metrics[name]), name


def test_network_can_fit_truth_labels_on_one_game(arrays: dict[str, np.ndarray]) -> None:
    hang = np.minimum(arrays["legal_hang"].astype(np.int64) * F.HANG_STEP, F.HANG_FULL) / F.HANG_FULL
    worth = np.where(arrays["legal_loses"], 0.0, 0.9 - 0.7 * hang)  # a stand-in for the engine: moves that cost something rate lower
    steps = np.round(worth * F.TRUTH_STEPS).astype(np.uint8)
    steps[np.arange(len(steps)) % 3 == 0] = F.TRUTH_UNKNOWN
    fitted = Samples.from_arrays({**arrays, "legal_truth": steps}, device="cpu")
    torch.manual_seed(0)
    model = FogNet(channels=32, blocks=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    batch = fitted.batch(torch.arange(len(fitted)))
    weights = torch.ones(len(fitted))
    first, start = None, {}
    for _ in range(80):
        losses, metrics = compute_losses(model(build_planes(batch)), batch, weights)
        first, start = (first, start) if first is not None else (float(losses["truth"].detach()), metrics)
        optimizer.zero_grad()
        losses["total"].backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        losses, metrics = compute_losses(model(build_planes(batch)), batch, weights)
    assert float(losses["truth"]) < 0.6 * first  # the floor is the labels' own entropy, about 0.4
    assert start["truth_error"] > 0.2 and metrics["truth_error"] < 0.06
    assert start["truth_regret"] > 0.08 and metrics["truth_regret"] < 0.02
    assert metrics["truth_rows"] == 1.0 and metrics["truth_best"] > 0.8


# ------------------------------------------------------------------ training the truth head: --init, --truth-weight, --freeze-trunk

SHARDS = ["ds-00000.npz", "ds-00001.npz", "ds-00002.npz"]


def _plain_dataset(folder: Path, games: list[dict]) -> Path:
    folder.mkdir(exist_ok=True)
    return _dataset(folder, games)


def _labelled_dataset(folder: Path, games: list[dict]) -> Path:
    out = _plain_dataset(folder, games)
    _label_shards(out, SHARDS)
    return out


def _cli(data: Path, run: Path, *more: str) -> list[str]:
    return ["--data", str(data), "--out", str(run), "--channels", "8", "--blocks", "1", "--batch", "16", "--eval-every", "2",
            "--log-every", "1", "--warmup", "1", "--device", "cpu", "--holdout-every", "3", *more]


def _checkpoint(path: Path, seed: int = 5, channels: int = 8, blocks: int = 1, drop: tuple[str, ...] = ()) -> Path:
    """A checkpoint of a network made from ``seed``, without the state entries that start with ``drop``."""
    torch.manual_seed(seed)
    state = FogNet(channels=channels, blocks=blocks).state_dict()
    torch.save({"model": {name: value for name, value in state.items() if not name.startswith(drop)},
                "config": {"channels": channels, "blocks": blocks}}, path)
    return path


def _log_rows(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]


def test_the_training_log_carries_the_truth_numbers_only_with_labels(tmp_path: Path, games: list[dict]) -> None:
    labelled, plain = _labelled_dataset(tmp_path / "a", games), _plain_dataset(tmp_path / "b", games)
    assert train_cli.main(_cli(labelled, tmp_path / "with", "--steps", "2")) == 0
    assert train_cli.main(_cli(plain, tmp_path / "without", "--steps", "2")) == 0
    names = ("loss_truth", "truth_error", "truth_rows")
    for row in _log_rows(tmp_path / "with"):
        assert all(name in row for name in names) and row["truth_rows"] > 0, row["split"]
        assert row["loss_total"] > row["loss_truth"] * LOSS_WEIGHTS["truth"] > 0
    for row in _log_rows(tmp_path / "without"):
        assert not [name for name in row if "truth" in name], row["split"]


def test_init_starts_from_a_checkpoint_without_the_truth_head(tmp_path: Path, games: list[dict]) -> None:
    data = _labelled_dataset(tmp_path / "data", games)
    old = _checkpoint(tmp_path / "old.pt", seed=5, drop=TRUTH_HEAD)
    run = tmp_path / "run"
    assert train_cli.main(_cli(data, run, "--steps", "2", "--lr", "0", "--init", str(old))) == 0  # lr 0: the weights stay put
    after = torch.load(run / "ckpt-last.pt", weights_only=False)["model"]
    before = torch.load(old, weights_only=True)["model"]
    fresh = FogNet(channels=8, blocks=1)
    trained = [name for name, _ in fresh.named_parameters() if not name.startswith(TRUTH_HEAD)]
    assert trained and all(torch.equal(after[name], before[name]) for name in trained)
    assert set(after) == set(fresh.state_dict()) and any(name.startswith(TRUTH_HEAD) for name in after)
    assert json.loads((run / "config.json").read_text())["init"] == str(old)
    train_cli.main(_cli(data, tmp_path / "plain", "--steps", "2", "--lr", "0"))  # without --init: the seed's own weights
    other = torch.load(tmp_path / "plain" / "ckpt-last.pt", weights_only=False)["model"]
    assert not all(torch.equal(after[name], other[name]) for name in trained)
    trainer_made = tmp_path / "plain" / "ckpt-best.pt"
    assert train_cli.main(_cli(data, tmp_path / "next", "--steps", "2", "--lr", "0", "--init", str(trainer_made))) == 0
    again = torch.load(tmp_path / "next" / "ckpt-last.pt", weights_only=False)["model"]  # a checkpoint of the trainer's own
    assert all(torch.equal(again[name], other[name]) for name in trained)


def test_init_refuses_a_checkpoint_that_is_not_this_network(tmp_path: Path, games: list[dict]) -> None:
    data = _plain_dataset(tmp_path / "data", games)
    foreign = {
        "extra": _checkpoint(tmp_path / "extra.pt"),
        "missing": _checkpoint(tmp_path / "missing.pt", drop=("stem.0.weight",)),
        "deeper": _checkpoint(tmp_path / "deeper.pt", blocks=2),
        "wider": _checkpoint(tmp_path / "wider.pt", channels=16),
        "policy": _checkpoint(tmp_path / "policy.pt", drop=("policy_from.",)),  # a head that is not optional
    }
    saved = torch.load(foreign["extra"], weights_only=True)
    saved["model"]["mystery.weight"] = torch.zeros(1)
    torch.save(saved, foreign["extra"])
    for name, path in foreign.items():
        with pytest.raises(ValueError, match="does not fit"):
            train_cli.main(_cli(data, tmp_path / f"run-{name}", "--steps", "1", "--init", str(path)))
    for path in (_checkpoint(tmp_path / "no-risk.pt", drop=("risk_from.", "risk_to.")),
                 _checkpoint(tmp_path / "no-danger.pt", drop=("danger.",))):  # the optional heads may be missing
        assert train_cli.main(_cli(data, tmp_path / f"run-{path.stem}", "--steps", "1", "--init", str(path))) == 0


def test_init_and_resume_do_not_go_together(tmp_path: Path, games: list[dict], capsys: pytest.CaptureFixture) -> None:
    data = _plain_dataset(tmp_path / "data", games)
    old = _checkpoint(tmp_path / "old.pt")
    with pytest.raises(SystemExit) as refused:
        train_cli.main(_cli(data, tmp_path / "run", "--steps", "2", "--init", str(old), "--resume"))
    error = capsys.readouterr().err
    assert refused.value.code == 2 and "--init" in error and "--resume" in error and "unrecognized" not in error
    assert not (tmp_path / "run" / "metrics.jsonl").exists()  # refused before anything was trained


def test_truth_weight_sets_the_loss_weight_and_defaults_to_the_table(tmp_path: Path, games: list[dict],
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setitem(LOSS_WEIGHTS, "truth", 3.0)  # main sets the table, as it does for the policy settings: undo it afterwards
    data = _labelled_dataset(tmp_path / "data", games)
    assert train_cli.main(_cli(data, tmp_path / "default", "--steps", "1")) == 0
    assert LOSS_WEIGHTS["truth"] == 3.0
    assert train_cli.main(_cli(data, tmp_path / "half", "--steps", "1", "--truth-weight", "0.5")) == 0
    assert LOSS_WEIGHTS["truth"] == 0.5
    row = _log_rows(tmp_path / "half")[0]
    assert row["loss_total"] == pytest.approx(sum(LOSS_WEIGHTS[name] * row[f"loss_{name}"] for name in LOSS_WEIGHTS), rel=1e-4)
    saved = {name: json.loads((tmp_path / name / "config.json").read_text())["truth_weight"] for name in ("default", "half")}
    assert saved == {"default": 3.0, "half": 0.5}  # the weight the run really used, whether or not it was given
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            train_cli.main(_cli(data, tmp_path / "bad", "--steps", "1", "--truth-weight", bad))
    error = capsys.readouterr().err
    assert "--truth-weight" in error and "unrecognized" not in error


def test_freeze_trunk_trains_the_truth_head_and_nothing_else_not_even_batch_norm_statistics(tmp_path: Path, games: list[dict]) -> None:
    data = _labelled_dataset(tmp_path / "data", games)
    start = _checkpoint(tmp_path / "start.pt", seed=7)  # the whole network, truth head included
    before = torch.load(start, weights_only=True)["model"]
    assert any(name.endswith("running_var") for name in before) and any(name.endswith("num_batches_tracked") for name in before)
    common = ["--steps", "4", "--lr", "0.01", "--init", str(start)]  # an evaluation at steps 2 and 4: it ends in model.train()
    assert train_cli.main(_cli(data, tmp_path / "frozen", *common, "--freeze-trunk")) == 0
    frozen = torch.load(tmp_path / "frozen" / "ckpt-last.pt", weights_only=False)["model"]
    assert set(frozen) == set(before)
    for name, value in before.items():
        if name.startswith(TRUTH_HEAD):
            assert not torch.equal(frozen[name], value), name  # the head moved ...
        else:
            assert torch.equal(frozen[name], value), name  # ... and every weight and every statistic stayed bit-identical
    assert train_cli.main(_cli(data, tmp_path / "free", *common)) == 0  # the same run without the flag moves them
    free = torch.load(tmp_path / "free" / "ckpt-last.pt", weights_only=False)["model"]
    assert not torch.equal(free["stem.0.weight"], before["stem.0.weight"])
    assert not torch.equal(free["stem.1.running_mean"], before["stem.1.running_mean"])
    assert int(free["stem.1.num_batches_tracked"]) > 0 and int(frozen["stem.1.num_batches_tracked"]) == 0
    assert train_cli.main(_cli(data, tmp_path / "frozen", "--steps", "6", "--lr", "0.01", "--resume", "--freeze-trunk")) == 0
    resumed = torch.load(tmp_path / "frozen" / "ckpt-last.pt", weights_only=False)
    assert resumed["step"] == 6  # a resumed run keeps the trunk still as well
    assert all(torch.equal(resumed["model"][name], value) for name, value in before.items() if not name.startswith(TRUTH_HEAD))


def test_freeze_trunk_leaves_only_the_truth_head_to_learn_and_the_trunk_in_evaluation_mode(samples: Samples) -> None:
    model = FogNet(channels=8, blocks=1)
    train_cli.freeze_trunk(model)
    assert {name for name, parameter in model.named_parameters() if parameter.requires_grad} == {
        f"{head}{kind}" for head in ("truth_from.", "truth_to.") for kind in ("weight", "bias")}
    ratings = torch.full((4,), 1800.0)
    model.train()
    train_cli.evaluate(model, samples, torch.arange(8), ratings, torch.device("cpu"), 4)  # which ends by putting it in train mode
    assert model.training and not model.stem.training and not model.tower.training
    assert all(not module.training for module in (*model.stem.modules(), *model.tower.modules()))
    assert model.truth_from.training and model.policy_from.training
    plain = FogNet(channels=8, blocks=1)
    train_cli.evaluate(plain, samples, torch.arange(8), ratings, torch.device("cpu"), 4)
    assert plain.stem.training and plain.tower.training  # an ordinary run is as it was


def test_freeze_trunk_needs_truth_labels_to_learn_from(tmp_path: Path, games: list[dict], capsys: pytest.CaptureFixture) -> None:
    data = _plain_dataset(tmp_path / "data", games)
    with pytest.raises(SystemExit) as refused:
        train_cli.main(_cli(data, tmp_path / "run", "--steps", "2", "--freeze-trunk"))
    error = capsys.readouterr().err
    assert refused.value.code == 2 and "--freeze-trunk" in error and "truth" in error and "unrecognized" not in error


@pytest.mark.parametrize(("labelled_data", "losses", "best_step"), [
    (True, [(3.0, 1.0), (2.0, 2.0), (1.0, 3.0)], 2),  # the policy loss falls all the time, the truth loss only at first
    (True, [(1.0, 3.0), (2.0, 1.0), (3.0, 2.0)], 4),
    (False, [(3.0, 1.0), (2.0, 2.0), (1.0, 3.0)], 6),  # without labels the policy loss decides, as ever
    (False, [(1.0, 3.0), (2.0, 1.0), (3.0, 2.0)], 2),
])
def test_the_best_checkpoint_follows_the_truth_loss_when_the_data_has_labels(
    tmp_path: Path, games: list[dict], monkeypatch: pytest.MonkeyPatch, labelled_data: bool,
    losses: list[tuple[float, float]], best_step: int,
) -> None:
    data = _labelled_dataset(tmp_path / "data", games) if labelled_data else _plain_dataset(tmp_path / "data", games)
    summaries = iter({"loss_policy": policy, "loss_truth": truth} for policy, truth in losses)
    monkeypatch.setattr(train_cli, "evaluate", lambda *args, **kwargs: next(summaries))
    run = tmp_path / "run"
    assert train_cli.main(_cli(data, run, "--steps", "6")) == 0
    best, last = torch.load(run / "ckpt-best.pt", weights_only=False), torch.load(run / "ckpt-last.pt", weights_only=False)
    assert last["step"] == 6 and best["step"] == best_step
    assert best["best"] == (min(truth for _, truth in losses) if labelled_data else min(policy for policy, _ in losses))
