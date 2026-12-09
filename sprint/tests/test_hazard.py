"""The offline king-safety benchmark: its bookkeeping, not the engine."""
from __future__ import annotations

import io
import random

import pytest

from sprint.arena import hazard
from sprint.starter_rules import FowBoard, observation


def test_variant_text_separates_search_options_from_guidance() -> None:
    assert hazard.parse_variant("base") == ("base", {}, {})
    name, options, guidance = hazard.parse_variant("soft:risk_rule=2,risk_strength=0.5,guide.thin_strength=0.6")
    assert name == "soft" and options == {"risk_rule": 2.0, "risk_strength": 0.5} and guidance == {"thin_strength": 0.6}
    with pytest.raises(ValueError):
        hazard.parse_variant(":risk_rule=1")


def test_loses_king_reads_the_true_board_and_restores_it() -> None:
    board = FowBoard("4r2k/8/8/8/8/8/q3R3/4K3 w - - 0 1")
    before = board.fen()
    assert hazard.loses_king(board, board.parse_uci("e2a2"))  # taking the queen opens the file to the rook on e8
    assert not hazard.loses_king(board, board.parse_uci("e2e8"))
    assert not hazard.loses_king(board, board.parse_uci("e2e3"))
    assert board.fen() == before


def test_situation_tells_a_seen_check_from_an_unseen_one() -> None:
    quiet = FowBoard("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert hazard.situation(quiet, observation(quiet, True)) == "quiet"
    seen = FowBoard("4k3/8/8/8/8/8/4q3/4K3 w - - 0 1")  # the queen stands next to the king
    assert hazard.situation(seen, observation(seen, True)) == "visible_check"
    unseen = FowBoard("4k3/8/8/8/7b/8/8/4K3 w - - 0 1")  # a bishop two squares off the king's reach
    assert hazard.situation(unseen, observation(unseen, True)) == "hidden_check"


def test_last_stats_reads_the_bots_latest_report() -> None:
    log = io.StringIO()
    log.write('{"move":"e2e4","check_mass":0.0,"n":1}\n[search_bot] problem: x\n{"move":"g1f3","check_mass":0.25,"value":0.1,"n":2}\n')
    assert hazard.last_stats(log) == {"check_mass": 0.25, "value": 0.1}
    assert hazard.last_stats(io.StringIO("not json\n")) == {}


def test_tested_plies_are_the_last_ones_plus_a_random_few() -> None:
    own = list(range(0, 60, 2))
    chosen = hazard.test_plies(own, late=6, early=4, rng=random.Random(1))
    assert set(own[-6:]) <= chosen and len(chosen) == 10 and chosen <= set(own)
    assert hazard.test_plies(own[:3], late=6, early=4, rng=random.Random(1)) == set(own[:3])


def test_summary_counts_fatal_choices_and_pairs_variants_with_the_reference() -> None:
    def row(situation: str, base: bool, other: bool, played: bool = False) -> dict:
        return {"situation": situation, "played_fatal": played,
                "variants": {"base": {"fatal": base}, "other": {"fatal": other}}}

    rows = [row("quiet", True, False, True), row("quiet", False, False), row("hidden_check", False, True),
            row("visible_check", True, True)]
    summary = hazard.summarize(rows, ["base", "other"])
    assert summary["decisions"] == 4 and summary["played_fatal"] == 1
    assert summary["base"]["fatal"] == 2 and summary["other"]["fatal"] == 2
    assert summary["other"]["fixed_vs_base"] == 1 and summary["other"]["broken_vs_base"] == 1
    assert summary["other"]["fatal_by_situation"] == {"quiet": 0, "hidden_check": 1, "visible_check": 1}
