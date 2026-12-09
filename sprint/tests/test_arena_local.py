"""The local arena's seeds: two matches must be able to use different ones.

Matches that share their seeds share their opening luck, so a difference
between them says nothing; ``--seed-base`` gives each match its own.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sprint.arena import local


def test_default_seeds_are_the_ones_earlier_matches_used() -> None:
    assert local.game_seeds(0) == (1000, 501000)
    assert local.game_seeds(29) == (1029, 501029)


def test_the_two_bots_never_share_a_seed_within_a_match() -> None:
    seeds_a, seeds_b = zip(*(local.game_seeds(pair, 7000) for pair in range(2000)))
    assert not set(seeds_a) & set(seeds_b)


def test_matches_with_different_bases_share_no_seed() -> None:
    first = {seed for pair in range(500) for seed in local.game_seeds(pair, 1000)}
    second = {seed for pair in range(500) for seed in local.game_seeds(pair, 1000 + 500)}
    assert not first & second


def test_negative_seed_base_is_rejected() -> None:
    with pytest.raises(ValueError):
        local.game_seeds(0, -1)


def test_commands_get_their_own_seed() -> None:
    argv_a, argv_b = local.bot_commands("bot --seed {seed} --x", "other --seed {seed}", pair=3, seed_base=2000)
    assert argv_a == ["bot", "--seed", "2003", "--x"]
    assert argv_b == ["other", "--seed", "502003"]
    # {pair} is the same number for both bots of a game and for both games of a pair.
    argv_a, argv_b = local.bot_commands("bot --book {pair}", "other --book {pair} --seed {seed}", pair=3, seed_base=2000)
    assert argv_a == ["bot", "--book", "2003"] and argv_b == ["other", "--book", "2003", "--seed", "502003"]


def test_seed_base_reaches_the_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                       capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.chdir(tmp_path)  # main() changes directory and environment; both are put back afterwards
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    baseline = "python starter/baseline.py --seed {seed}"
    out = tmp_path / "match"
    status = local.main(["--a", baseline, "--b", baseline, "--pairs", "1", "--base", "5", "--increment", "0.1",
                         "--max-plies", "6", "--workers", "1", "--seed-base", "4000", "--out", str(out)])
    capsys.readouterr()
    assert status == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["config"]["seed_base"] == 4000
    assert summary["overall"]["games"] == 2
