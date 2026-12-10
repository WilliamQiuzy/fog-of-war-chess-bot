"""The submission ZIP must be self-contained, minimal and reproducible."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sprint.box.package_bot import HYBRID_SOURCES, SOURCES, build, check  # noqa: E402
from sprint.train.model import FogNet  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ckpt") / "ckpt.pt"
    model = FogNet(channels=8, blocks=1)
    torch.save({"model": model.state_dict(), "optimizer": {"state": {0: torch.ones(3_000_000)}},
                "config": {"channels": 8, "blocks": 1, "data": "/Users/someone/private/path"}}, path)
    return path


def test_zip_contains_exactly_the_runtime_files(tmp_path: Path, checkpoint: Path) -> None:
    manifest = build(checkpoint, tmp_path / "bot.zip", temperature=0.3)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        names = archive.namelist()
        run_sh = archive.read("run.sh").decode()
        model_bytes = archive.read("model.pt")
        assert archive.getinfo("run.sh").external_attr >> 16 == 0o755
    assert sorted(names) == sorted([*SOURCES, "run.sh", "model.pt"])
    assert names[0] != "/" and not any(name.endswith((".pyc", "/")) or ".git" in name for name in names)
    assert "sprint.bot.net_bot" in run_sh and "--temperature 0.3" in run_sh
    assert b"/Users/someone/private/path" not in model_bytes  # no training paths leak into the upload
    assert len(model_bytes) < 2_000_000  # the 12 MB of optimizer state was dropped
    assert manifest["zip_bytes"] == (tmp_path / "bot.zip").stat().st_size
    assert set(manifest["entries"]) == set(names)


def test_same_inputs_give_identical_bytes(tmp_path: Path, checkpoint: Path) -> None:
    first = build(checkpoint, tmp_path / "a.zip", temperature=0.3)
    second = build(checkpoint, tmp_path / "b.zip", temperature=0.3)
    assert first["zip_sha256"] == second["zip_sha256"]
    assert build(checkpoint, tmp_path / "c.zip", temperature=0.1)["zip_sha256"] != first["zip_sha256"]


def test_unpacked_zip_plays_both_colours_without_the_repository(tmp_path: Path, checkpoint: Path) -> None:
    build(checkpoint, tmp_path / "bot.zip", temperature=0.3)
    report = check(tmp_path / "bot.zip", Path(sys.executable).parent)
    assert report["passed"], report
    assert len(report["games"]) == 2 and report["bytecode_written"] == []


def test_hybrid_zip_carries_the_search_sources_and_a_build_script(tmp_path: Path, checkpoint: Path) -> None:
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=4)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        names = set(archive.namelist())
        run_sh, build_sh = archive.read("run.sh").decode(), archive.read("build.sh").decode()
    assert names >= {*SOURCES, *HYBRID_SOURCES, "run.sh", "build.sh", "model.pt"}
    assert {"sprint/search/capi.cpp", "sprint/search/fowsearch.h", "sprint/search/belief.hpp",
            "sprint/engine/fow.cpp", "sprint/engine/fow.hpp", "sprint/search/build.sh"} <= names
    # Nothing compiled on this machine, and nothing the bot does not load.
    assert not any("/build/" in name or name.endswith((".dylib", ".so", ".a", ".o", ".pyc")) for name in names)
    assert not any(name.startswith(("sprint/tests/", "sprint/train/train", "sprint/arena/")) for name in names)
    assert "sprint.bot.hybrid_bot" in run_sh and "--variety 4" in run_sh and "FOW_SEARCH_NO_BUILD=1" in run_sh
    assert "sprint/search/build.sh" in build_sh and "--self-test" in build_sh
    assert manifest["kind"] == "hybrid" and manifest["variety"] == 4
    assert build(checkpoint, tmp_path / "again.zip", kind="hybrid", variety=4)["zip_sha256"] == manifest["zip_sha256"]


def test_search_options_are_written_into_the_launcher_in_a_fixed_order(tmp_path: Path, checkpoint: Path) -> None:
    options = {"risk_strength": 1.0, "loss_tolerance": 0.0, "caution": 0.12}
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, options=options)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        run_sh = archive.read("run.sh").decode()
    assert "--option caution=0.12 --option loss_tolerance=0.0 --option risk_strength=1.0" in run_sh
    assert run_sh.rstrip().endswith('"$@"')
    assert manifest["options"] == options
    shuffled = dict(reversed(list(options.items())))
    again = build(checkpoint, tmp_path / "again.zip", kind="hybrid", variety=6, options=shuffled)
    assert again["zip_sha256"] == manifest["zip_sha256"]
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid", variety=6)
    assert "--option" not in zipfile.ZipFile(tmp_path / "plain.zip").read("run.sh").decode() and "options" not in plain


def test_evaluation_weights_travel_in_the_zip_and_are_checked_by_its_build(tmp_path: Path, checkpoint: Path) -> None:
    import json

    from sprint.search import pywrap

    weights = tmp_path / "fit.json"
    weights.write_text(json.dumps({"features": pywrap.eval_layout(), "weights": [0] * pywrap.eval_weight_count()}))
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, eval_weights=weights)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        run_sh, build_sh = archive.read("run.sh").decode(), archive.read("build.sh").decode()
        assert archive.read("eval.json") == weights.read_bytes()
    assert "--eval-weights eval.json" in run_sh and run_sh.rstrip().endswith('"$@"')
    assert "--eval-weights eval.json --self-test" in build_sh
    assert len(manifest["eval_weights"]) == 64
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid", variety=6)
    assert "eval_weights" not in plain and "eval.json" not in zipfile.ZipFile(tmp_path / "plain.zip").namelist()


def test_the_evaluation_net_guidance_and_repertoire_travel_in_the_zip(tmp_path: Path, checkpoint: Path) -> None:
    import json

    from sprint.search import pywrap
    from sprint.train import eval_net

    weights = tmp_path / "fit.json"
    weights.write_text(json.dumps({"features": pywrap.eval_layout(), "weights": [0] * pywrap.eval_weight_count()}))
    net = tmp_path / "fit.bin"
    eval_net.write_net(net, eval_net.EvalNet(16, 0).integers(), pywrap.eval_layout())
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, options={"net_margin": 400.0},
                     eval_weights=weights, eval_net=net, guide={"weight_strength": 0.0}, repertoire="slav")
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        run_sh, build_sh = archive.read("run.sh").decode(), archive.read("build.sh").decode()
        assert archive.read("net.bin") == net.read_bytes()
        assert "sprint/search/evalnet.cpp" in archive.namelist() and "sprint/search/evalnet.hpp" in archive.namelist()
    for flag in ("--eval-weights eval.json", "--eval-net net.bin", "--guide weight_strength=0.0", "--repertoire slav",
                 "--option net_margin=400.0"):
        assert flag in run_sh
    assert run_sh.rstrip().endswith('"$@"') and "--eval-weights eval.json --eval-net net.bin --self-test" in build_sh
    assert len(manifest["eval_net"]) == 64 and manifest["guide"] == {"weight_strength": 0.0} and manifest["repertoire"] == "slav"
    with pytest.raises(ValueError):
        build(checkpoint, tmp_path / "bad.zip", kind="hybrid", variety=6, eval_net=net)


def test_the_opponent_network_travels_in_the_zip_and_is_checked_by_its_build(tmp_path: Path, checkpoint: Path) -> None:
    import numpy as np

    from sprint.search import pywrap

    net = tmp_path / "opp.bin"
    pywrap.write_opponent_net(net, 4, 4, np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32))
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, opponent_net=net)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        assert archive.read("opp.bin") == net.read_bytes()
        assert " --opponent-net opp.bin" in archive.read("run.sh").decode()
        assert "--opponent-net opp.bin --self-test" in archive.read("build.sh").decode()
    assert len(manifest["opponent_net"]) == 64
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid", variety=6)
    assert "opponent_net" not in plain and "opp.bin" not in zipfile.ZipFile(tmp_path / "plain.zip").namelist()


def test_the_larger_opponent_model_travels_with_the_plain_one(tmp_path: Path, checkpoint: Path) -> None:
    import numpy as np

    from sprint.search import pywrap

    net, former = tmp_path / "opp.bin", tmp_path / "former.bin"
    pywrap.write_opponent_net(net, 4, 4, np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32))
    shape = (8, 1, 2, 16, 4)
    pywrap.write_opponent_former(former, shape, np.zeros(pywrap.former_flat_size(8, 1, 16, 4), dtype=np.float32))
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, opponent_net=net, opponent_former=former)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        assert archive.read("former.bin") == former.read_bytes()
        assert " --opponent-net opp.bin --opponent-former former.bin" in archive.read("run.sh").decode()
        assert "--opponent-former former.bin --self-test" in archive.read("build.sh").decode()
    assert len(manifest["opponent_former"]) == 64
    with pytest.raises(ValueError):
        build(checkpoint, tmp_path / "alone.zip", kind="hybrid", variety=6, opponent_former=former)


def test_the_teams_of_a_team_aware_opponent_model_travel_with_it(tmp_path: Path, checkpoint: Path) -> None:
    import numpy as np

    from sprint.search import pywrap

    net, teams = tmp_path / "opp.bin", tmp_path / "teams.bin"
    pywrap.write_opponent_net(net, 4, 4, np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32))
    table = np.arange(12, dtype=np.float32).reshape(3, 4)
    pywrap.write_opponent_teams(teams, table)
    assert np.array_equal(pywrap.read_opponent_teams(teams), table)
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, opponent_net=net, opponent_teams=teams)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        assert archive.read("teams.bin") == teams.read_bytes()
        assert " --opponent-net opp.bin --opponent-teams teams.bin" in archive.read("run.sh").decode()
        assert "--opponent-teams teams.bin --self-test" in archive.read("build.sh").decode()
    assert len(manifest["opponent_teams"]) == 64
    with pytest.raises(ValueError):
        build(checkpoint, tmp_path / "alone.zip", kind="hybrid", variety=6, opponent_teams=teams)
    teams.write_bytes(teams.read_bytes()[:-4])
    with pytest.raises(pywrap.SearchError):
        pywrap.read_opponent_teams(teams)


def test_the_truth_network_travels_slimmed_in_the_zip_and_is_checked_by_its_build(tmp_path: Path, checkpoint: Path) -> None:
    from sprint.bot.hybrid_bot import self_test
    from sprint.bot.model_io import load_net

    torch.manual_seed(1)
    truth = tmp_path / "truth-ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "optimizer": {"state": {0: torch.ones(3_000_000)}},
                "config": {"channels": 8, "blocks": 1, "data": "/Users/someone/private/path"}, "eval": {"loss_truth": 0.5}}, truth)
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, options={"truth_weight": 0.3}, truth_checkpoint=truth)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        names = set(archive.namelist())
        truth_bytes = archive.read("truth.pt")
        run_sh, build_sh = archive.read("run.sh").decode(), archive.read("build.sh").decode()
        assert archive.getinfo("truth.pt").external_attr >> 16 == 0o644
    assert "truth.pt" in names and "model.pt" in names
    assert b"/Users/someone/private/path" not in truth_bytes and len(truth_bytes) < 2_000_000  # as the model: no training state
    assert " --truth-checkpoint truth.pt" in run_sh and "--option truth_weight=0.3" in run_sh and run_sh.rstrip().endswith('"$@"')
    assert "--truth-checkpoint truth.pt --self-test" in build_sh and build_sh.index("--truth-checkpoint") < build_sh.index("--self-test")
    assert len(manifest["truth_checkpoint"]) == 64 and manifest["entries"]["truth.pt"] == manifest["truth_checkpoint"]
    assert manifest["truth_checkpoint"] == hashlib.sha256(truth_bytes).hexdigest()
    shipped = tmp_path / "shipped"
    shipped.mkdir()
    (shipped / "truth.pt").write_bytes(truth_bytes)
    (shipped / "model.pt").write_bytes(zipfile.ZipFile(tmp_path / "bot.zip").read("model.pt"))
    assert load_net(shipped / "truth.pt").has_truth
    assert self_test(shipped / "model.pt", truth_checkpoint=shipped / "truth.pt") == []  # what its build.sh asks of it
    again = build(checkpoint, tmp_path / "again.zip", kind="hybrid", variety=6, options={"truth_weight": 0.3}, truth_checkpoint=truth)
    assert again["zip_sha256"] == manifest["zip_sha256"]
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid", variety=6)
    assert "truth_checkpoint" not in plain
    with zipfile.ZipFile(tmp_path / "plain.zip") as archive:
        assert "truth.pt" not in archive.namelist()
        assert "truth" not in archive.read("run.sh").decode() and "truth" not in archive.read("build.sh").decode()
    assert plain["zip_sha256"] != manifest["zip_sha256"]


def test_a_truth_network_that_was_never_fitted_on_truth_labels_is_refused(tmp_path: Path, checkpoint: Path) -> None:
    """A fit on data without labels saves a truth head too -- random numbers under the same names."""
    torch.manual_seed(1)
    fitted = FogNet(channels=8, blocks=1).state_dict()
    unlabelled, headless = tmp_path / "unlabelled.pt", tmp_path / "headless.pt"
    torch.save({"model": fitted, "config": {"channels": 8, "blocks": 1}, "eval": {"loss_policy": 2.0}}, unlabelled)
    torch.save({"model": {name: value for name, value in fitted.items() if not name.startswith("truth_")},
                "config": {"channels": 8, "blocks": 1}, "eval": {"loss_truth": 0.5}}, headless)
    for bad in (unlabelled, headless):
        with pytest.raises(ValueError, match="truth"):
            build(checkpoint, tmp_path / "bot.zip", kind="hybrid", variety=6, options={"truth_weight": 0.3}, truth_checkpoint=bad)
    assert not (tmp_path / "bot.zip").exists()


def test_the_truth_network_goes_with_the_other_files_and_the_command_line_takes_it(tmp_path: Path, checkpoint: Path) -> None:
    from sprint.box.package_bot import main

    torch.manual_seed(1)
    truth = tmp_path / "truth-ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}, "eval": {"loss_truth": 0.5}}, truth)
    out = tmp_path / "cli.zip"
    assert main(["--checkpoint", str(checkpoint), "--out", str(out), "--kind", "hybrid", "--option", "truth_weight=0.3",
                 "--truth-checkpoint", str(truth)]) == 0
    manifest = json.loads(out.with_suffix(".manifest.json").read_text())
    assert len(manifest["truth_checkpoint"]) == 64 and manifest["options"] == {"truth_weight": 0.3}
    with zipfile.ZipFile(out) as archive:
        assert "--truth-checkpoint truth.pt" in archive.read("run.sh").decode() and "truth.pt" in archive.namelist()
    built = build(checkpoint, tmp_path / "both.zip", kind="hybrid", truth_checkpoint=truth, repertoire="slav",
                  guide={"weight_strength": 0.0})
    with zipfile.ZipFile(tmp_path / "both.zip") as archive:
        run_sh = archive.read("run.sh").decode()
    assert "--repertoire slav" in run_sh and "--truth-checkpoint truth.pt" in run_sh and len(built["truth_checkpoint"]) == 64
    net = build(checkpoint, tmp_path / "net.zip", kind="net", truth_checkpoint=truth)  # the network alone has no use for it
    assert "truth_checkpoint" not in net and "truth.pt" not in zipfile.ZipFile(tmp_path / "net.zip").namelist()


def test_unpacked_hybrid_zip_builds_and_searches_every_move(tmp_path: Path, checkpoint: Path) -> None:
    build(checkpoint, tmp_path / "bot.zip", kind="hybrid")
    report = check(tmp_path / "bot.zip", Path(sys.executable).parent, base=8, increment=0.1)
    assert report["passed"], report
    assert report["built"] and report["bytecode_written"] == []
    assert len(report["games"]) == 2
    for game in report["games"]:
        assert game["searched_moves"] > 0 and game["fallbacks"] == 0 and game["problems"] == []


# --------------------------------------------------------------------------- an outside engine as the search's adviser


def _engine_release(folder: Path) -> tuple[Path, Path]:
    """A stand-in for the engine's release tarball (sources, licence, things the bot has no use for) and its network."""
    import io
    import tarfile

    network = b"not a real network"
    net = folder / f"nn-{hashlib.sha256(network).hexdigest()[:12]}.nnue"  # named after its content, as the real ones are
    files = {"Stockfish-sf_16/src/Makefile": b"build:\n\ttrue\n", "Stockfish-sf_16/src/main.cpp": b"int main() {}\n",
             "Stockfish-sf_16/src/evaluate.h": f'#define EvalFileDefaultName   "{net.name}"\n'.encode(),
             "Stockfish-sf_16/src/nnue/layers.h": b"// layers\n", "Stockfish-sf_16/Copying.txt": b"GPLv3\n",
             "Stockfish-sf_16/AUTHORS": b"many\n", "Stockfish-sf_16/README.md": b"readme\n",
             "Stockfish-sf_16/.github/workflows/build.yml": b"on: push\n", "Stockfish-sf_16/tests/perft.sh": b"#!/bin/bash\n"}
    tarball = folder / "sf_16.tar.gz"
    with tarfile.open(tarball, "w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    net.write_bytes(network)
    return tarball, net


def test_an_outside_engine_travels_as_source_and_is_built_before_the_self_test(tmp_path: Path, checkpoint: Path) -> None:
    tarball, net = _engine_release(tmp_path)
    out = tmp_path / "engine.zip"
    manifest = build(checkpoint, out, kind="hybrid", engine_source=tarball, engine_net=net)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        build_script = archive.read("build.sh").decode()
        launcher = archive.read("run.sh").decode()
        assert archive.read(f"stockfish/src/{net.name}") == b"not a real network"
    assert {"stockfish/src/Makefile", "stockfish/src/main.cpp", "stockfish/src/nnue/layers.h", "stockfish/Copying.txt",
            "stockfish/AUTHORS", "sprint/bot/engine_adviser.py"} <= names
    assert not any(".github" in name or name.startswith("stockfish/tests") or name == "stockfish/README.md" for name in names)
    assert "stockfish/src" in build_script and build_script.index("stockfish/src") < build_script.index("--self-test")
    assert "--engine stockfish/src/stockfish --self-test" in build_script     # an engine that does not answer fails the upload
    assert " --engine stockfish/src/stockfish" in launcher
    assert set(manifest["engine"]) == {"source", "net"} and all(len(digest) == 64 for digest in manifest["engine"].values())
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid")
    assert "engine" not in plain
    with zipfile.ZipFile(tmp_path / "plain.zip") as archive:
        assert "stockfish" not in archive.read("build.sh").decode() and "--engine" not in archive.read("run.sh").decode()


def test_a_network_the_engine_build_would_throw_away_is_refused(tmp_path: Path, checkpoint: Path) -> None:
    tarball, net = _engine_release(tmp_path)
    other = tmp_path / "nn-0123456789ab.nnue"  # not the one the sources name
    other.write_bytes(net.read_bytes())
    with pytest.raises(ValueError, match="evaluate.h"):
        build(checkpoint, tmp_path / "other.zip", kind="hybrid", engine_source=tarball, engine_net=other)
    net.write_bytes(b"half a download")  # the right name on the wrong content: make would delete it and want the network
    with pytest.raises(ValueError, match="content"):
        build(checkpoint, tmp_path / "broken.zip", kind="hybrid", engine_source=tarball, engine_net=net)


def test_the_engine_needs_both_its_sources_and_its_network(tmp_path: Path, checkpoint: Path) -> None:
    tarball, net = _engine_release(tmp_path)
    with pytest.raises(ValueError):
        build(checkpoint, tmp_path / "half.zip", kind="hybrid", engine_source=tarball)
    with pytest.raises(ValueError):
        build(checkpoint, tmp_path / "half.zip", kind="hybrid", engine_net=net)


def test_the_self_test_fails_an_engine_that_gives_no_advice(tmp_path: Path, checkpoint: Path) -> None:
    import shutil

    from sprint.bot.hybrid_bot import self_test

    problems = self_test(checkpoint, engine_path=tmp_path / "no-such-engine")
    assert any(line.startswith("engine:") for line in problems)
    real = shutil.which("stockfish") or ("/opt/homebrew/bin/stockfish" if Path("/opt/homebrew/bin/stockfish").exists() else None)
    if real is None:
        pytest.skip("no Stockfish on this machine")
    assert not any(line.startswith("engine:") for line in self_test(checkpoint, engine_path=real))


def test_a_prepared_table_travels_beside_the_bot_that_reads_it(tmp_path: Path, checkpoint: Path) -> None:
    table = tmp_path / "lines.json"
    table.write_text(json.dumps({"00" * 16: {"move": "e2e4"}}))
    manifest = build(checkpoint, tmp_path / "bot.zip", kind="hybrid", prepared=table)
    with zipfile.ZipFile(tmp_path / "bot.zip") as archive:
        assert archive.read("sprint/bot/prepared.json") == table.read_bytes()
    assert manifest["prepared"] == hashlib.sha256(table.read_bytes()).hexdigest()
    plain = build(checkpoint, tmp_path / "plain.zip", kind="hybrid")
    assert "prepared" not in plain and "sprint/bot/prepared.json" not in plain["entries"]


def test_a_prepared_table_that_is_no_table_is_refused(tmp_path: Path, checkpoint: Path) -> None:
    key = "00" * 16
    bad = ["[1, 2]", "{not json", json.dumps({key: "e2e4"}),
           json.dumps({"00": {"move": "e2e4"}}),  # a key that is no 32 hex digits
           json.dumps({key: {"move": "e2"}}),  # no move
           json.dumps({key: {"move": "e2e4", "wait": [0.6, 0.15]}}),  # a window the wrong way round
           json.dumps({key: {"move": "e2e4", "wait": [0.1]}}),
           json.dumps({key: {"fens": "8/8/8/8/8/8/8/8 w - - 0 1"}}),  # positions must be a list
           json.dumps({key: {"fens": []}}),
           json.dumps({key: {}}),  # an entry that says nothing
           '{"%s": {"move": "e2e4"}, "%s": {"move": "d2d4"}}' % (key, key)]  # the same key twice
    for text in bad:
        table = tmp_path / "lines.json"
        table.write_text(text)
        with pytest.raises(ValueError, match="prepared"):
            build(checkpoint, tmp_path / "bot.zip", kind="hybrid", prepared=table)
    table.write_text(json.dumps({"00" * 16: {"move": "e2e4"}}))
    with pytest.raises(ValueError, match="hybrid"):
        build(checkpoint, tmp_path / "bot.zip", kind="net", prepared=table)
    with pytest.raises(ValueError, match="prepared"):
        build(checkpoint, tmp_path / "bot.zip", kind="hybrid", prepared=tmp_path / "absent.json")


def test_the_shipped_tables_are_tables() -> None:
    from sprint.box.package_bot import REPO, prepared_table

    for name in ("models/v16/prepared.json", "models/v17-candidate/prepared.json"):
        assert prepared_table(REPO / name) == (REPO / name).read_bytes()
