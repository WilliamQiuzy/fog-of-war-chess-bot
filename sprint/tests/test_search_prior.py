"""The square prior: a network's guess at where the hidden pieces are, steering the
belief without biasing it.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider -rP \
        sprint/tests/test_search_prior.py

Environment:
    FOW_PRIOR_GAMES    games of the coverage experiment (default 12; each is followed for
                       both colours, at every budget, under every prior)
    FOW_PRIOR_BUDGETS  particle budgets (default 500,2000)
    FOW_PRIOR_WORKERS  worker processes (default min(4, cpu count))
    FOW_PRIOR_REPORT   also write the coverage table to this JSON file

The network also says how likely it is that I am in check right now
(``set_check_probability``): at choose() the particles in which my king is attacked are
rescaled as a group towards that number.

A prior is 64 x 7 log-probabilities: for every square, class 0 = no enemy piece there,
1..6 = enemy pawn..king.  A particle's score S sums, over the squares I cannot see, the
entry of the class the particle has there, each clamped to at least log(1e-4).
  thin_strength    which particles survive thinning: priority ~ weight * exp(strength * S),
                   with the survivors' weights corrected so that nothing is biased
  weight_strength  at choose() only: effective weight ~ weight * exp(strength * S)
"""
from __future__ import annotations

import json
import math
import multiprocessing
import os
import random
from collections import Counter
from pathlib import Path

import pytest

from sprint.search.pywrap import SearchEngine, SearchError, build_library
from sprint.search.testkit import POLICIES, chess, key_to_fen, play_reference_game, played_frames, referee

GAMES = int(os.environ.get("FOW_PRIOR_GAMES", 12))
BUDGETS = tuple(int(item) for item in os.environ.get("FOW_PRIOR_BUDGETS", "500,2000").split(","))
WORKERS = int(os.environ.get("FOW_PRIOR_WORKERS", min(4, os.cpu_count() or 1)))
REPORT = os.environ.get("FOW_PRIOR_REPORT")

FLOOR = math.log(1e-4)  # the clamp applied to every term of a score
CLASSES = "-pnbrqk"  # class index of an enemy piece letter (lower-cased)
TRUE_CLASS_PROBABILITY = 0.6  # the synthetic "informative" prior puts this on the truth
LONG_POLICIES = ("uniform_safe", "mixed", "castle", "en_passant", "promotion", "corner_capture", "king_walk", "uniform")
BUCKETS = ((0, 9), (10, 19), (20, 39), (40, 79), (80, 10**9))
# (label, kind of prior, thin_strength)
MODES = (
    ("no prior", None, 0.0),
    ("uniform prior, strength 1", "uniform", 1.0),
    ("informative, strength 0.5", "informative", 0.5),
    ("informative, strength 1", "informative", 1.0),
)
LONG = 60.0
# White to move; the queen on d5 is free.  In the first two a rook White cannot see attacks
# the king down the open g-file; the other two differ only in where the black king hides.
CHECKED = ("k5r1/8/8/3q4/8/8/5P1P/3R2K1 w - - 0 1", "k7/6r1/8/3q4/8/8/5P1P/3R2K1 w - - 0 1")
UNCHECKED = ("k7/8/8/3q4/8/8/5P1P/3R2K1 w - - 0 1", "1k6/8/8/3q4/8/8/5P1P/3R2K1 w - - 0 1")


@pytest.fixture(scope="session", autouse=True)
def library() -> Path:
    return build_library()


def _view(frame, white: bool) -> str:
    return frame.white if white else frame.black


def _enemy_class(char: str, white: bool) -> int:
    """Class of a board character for the side ``white``: 0 unless it is an enemy piece."""
    enemy = char.islower() if white else char.isupper()
    return CLASSES.index(char.lower()) if enemy and char != "-" else 0


def _truthful_prior(board: str, white: bool, confidence: float = TRUE_CLASS_PROBABILITY) -> list[float]:
    """``confidence`` on what really stands on each square, the rest spread over the other six classes."""
    table = []
    for char in board:
        truth = _enemy_class(char, white)
        table += [math.log(confidence if cls == truth else (1.0 - confidence) / 6.0) for cls in range(7)]
    return table


def _random_prior(rng: random.Random) -> list[float]:
    table = []
    for _ in range(64):
        raw = [rng.random() ** 3 + 1e-6 for _ in range(7)]
        table += [math.log(value / sum(raw)) for value in raw]
    return table


def _score(key: str, view: str, prior: list[float], white: bool) -> float:
    """S as defined at the top, straight from a particle key and the view."""
    board = key.split("/")[0]
    return sum(
        max(prior[7 * square + _enemy_class(board[square], white)], FLOOR) for square in range(64) if view[square] == "?"
    )


def _loses_king(key: str, uci: str) -> bool:
    board = referee.FowBoard(key_to_fen(key))
    mover = board.turn
    board.push_uci(uci)
    king = board.king(mover)
    return king is None or board.is_attacked_by(not mover, king)


def _play_through(engine: SearchEngine, moves, played, white: bool, upto: int, before=None, each=None) -> None:
    """Feed observations 0..upto (and my moves); ``before(ply)`` runs ahead of each observation."""
    for ply in range(upto + 1):
        if before is not None:
            before(ply)
        engine.observe(_view(played[ply], white))
        if each is not None:
            each(ply)
        if ply < upto and (played[ply].turn == "w") == white:
            engine.record_move(moves[ply])


# --------------------------------------------------------------------------- strength 0, misuse


def test_strength_zero_changes_nothing() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "prior:zero")
    played = played_frames(frames)[:40]
    stops = [ply for ply in range(8, len(played)) if played[ply].turn == "b"][::3]

    def run(with_prior: bool) -> list:
        rng = random.Random(3)
        trace = []
        with SearchEngine(False, seed=9, max_particles=40) as engine:
            engine.set_option("max_depth", 2)

            def before(ply: int) -> None:
                if with_prior:
                    engine.set_square_prior(_random_prior(rng), 0.0, 0.0)

            def each(ply: int) -> None:
                trace.append(engine.particles())
                if ply in stops:
                    uci, stats = engine.choose(100.0, LONG)
                    trace.append((uci, stats["nodes"], engine.last_decision()["top"]))

            _play_through(engine, moves, played, False, len(played) - 1, before, each)
            assert engine.stats()["thinned"] >= 2
        return trace

    assert run(True) == run(False)  # the same particles, weights, moves and values, bit for bit


def test_clearing_the_prior_restores_plain_behaviour() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "prior:clear")
    played = played_frames(frames)[:30]

    def run(early: str, late: str) -> tuple[list, list]:
        rng = random.Random(4)
        snapshots = {}
        with SearchEngine(False, seed=2, max_particles=20) as engine:
            def before(ply: int) -> None:
                table = _random_prior(rng)  # drawn every ply, so every run sees the same tables
                mode = early if ply < 10 else late
                if mode == "strong":
                    engine.set_square_prior(table, 1.0, 1.0)
                elif mode == "zero":
                    engine.set_square_prior(table, 0.0, 0.0)
                elif ply == 10:
                    engine.set_square_prior(None)

            def each(ply: int) -> None:
                snapshots[ply] = engine.particles()

            _play_through(engine, moves, played, False, len(played) - 1, before, each)
            assert engine.stats()["thinned"] >= 2
        return snapshots[9], snapshots[len(played) - 1]

    steered = run("strong", "cleared")
    assert steered == run("strong", "zero")  # clearing is the same as strength 0
    assert steered[0] != run("none", "none")[0]  # and before that the prior did pick other survivors


def test_malformed_priors_are_refused_and_dropped() -> None:
    board = referee.FowBoard()
    table = _truthful_prior("RNBQKBNRPPPPPPPP" + "-" * 32 + "pppppppprnbqkbnr", True)
    with SearchEngine(True, seed=1, max_particles=50) as engine:
        engine.set_square_prior(table, 0.5, 0.5)  # before any observation is fine
        engine.observe(referee.observation(board, True))
        with pytest.raises((SearchError, ValueError)):
            engine.set_square_prior(table[:-1], 0.5, 0.5)
        with pytest.raises(SearchError):
            engine.set_square_prior(table, -1.0, 0.0)
        with pytest.raises(SearchError):
            engine.set_square_prior(table, 0.0, float("nan"))
        with pytest.raises(SearchError):
            engine.set_square_prior([float("nan")] * 448, 0.5, 0.5)
        # After a refused call no prior is in force: the choice is the plain one.
        engine.set_option("max_depth", 2)
        uci, stats = engine.choose(100.0, LONG)
        assert "prior_ess" not in stats
    with SearchEngine(True, seed=1, max_particles=50) as plain:
        plain.observe(referee.observation(board, True))
        plain.set_option("max_depth", 2)
        assert plain.choose(100.0, LONG)[0] == uci


# --------------------------------------------------------------------------- weighting at choose()


def _weighting_case(seed: str, white: bool):
    """A mid-game belief in which some move loses the king in part of the particles."""
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], seed)
    played = played_frames(frames)
    for stop in range(14, len(played)):
        if (played[stop].turn == "w") != white:
            continue
        engine = SearchEngine(white, seed=4, max_particles=400)
        _play_through(engine, moves, played, white, stop)
        engine.set_option("max_depth", 1)
        engine.choose(100.0, LONG)
        risky = [entry["m"] for entry in engine.last_decision()["top"] if 0.02 < entry["l"] < 0.98]
        if len(risky) >= 2 and engine.particle_count() >= 50:
            return engine, _view(played[stop], white), risky
        engine.close()
    raise AssertionError("no suitable position")


@pytest.mark.parametrize(("seed", "white"), [("prior:weight:1", True), ("prior:weight:2", False)])
def test_choose_weights_particles_by_the_prior_without_touching_the_belief(seed: str, white: bool) -> None:
    engine, view, risky = _weighting_case(seed, white)
    with engine:
        rng = random.Random(seed)
        prior = _random_prior(rng)
        hidden = [square for square in range(64) if view[square] == "?"]
        seen = [square for square in range(64) if view[square] != "?"]
        prior[7 * hidden[0] + 0] = -50.0  # far below the clamp: counts as log(1e-4)
        for square in seen:  # what I can see is not scored at all
            prior[7 * square : 7 * square + 7] = [rng.uniform(-40.0, 0.0) for _ in range(7)]
        before, counters = engine.particles(), engine.stats()
        plain = {entry["m"]: entry["l"] for entry in engine.last_decision()["top"]}
        for strength in (0.3, 1.0):
            engine.set_square_prior(prior, 0.0, strength)
            _, stats = engine.choose(100.0, LONG)
            assert engine.particles() == before and engine.stats() == counters  # nothing written back
            scores = [_score(key, view, prior, white) for key, _ in before]
            top = max(scores)
            effective = [weight * math.exp(strength * (score - top)) for (_, weight), score in zip(before, scores)]
            total = sum(effective)
            assert engine.search_weights() == pytest.approx([value / total for value in effective], abs=1e-12)
            table = {entry["m"]: entry["l"] for entry in engine.last_decision()["top"]}
            for move in risky:
                lost = sum(e for (key, _), e in zip(before, effective) if _loses_king(key, move)) / total
                assert table[move] == pytest.approx(lost, abs=2e-4), (move, strength)
            assert any(abs(table[move] - plain[move]) > 1e-3 for move in risky)  # it does change the picture
            assert stats["prior_ess"] == pytest.approx(total**2 / sum(e * e for e in effective), abs=0.06)
        engine.set_square_prior(None)
        engine.choose(100.0, LONG)
        assert {entry["m"]: entry["l"] for entry in engine.last_decision()["top"]} == plain


# --------------------------------------------------------------------------- thinning


def test_thinning_with_a_prior_stays_unbiased_and_follows_the_prior() -> None:
    """Over many seeds a particle's mean weight is its exact weight, prior or not; what the
    prior changes is how often a particle survives."""
    moves, frames, _, _ = play_reference_game(POLICIES["uniform_safe"], "unbiased")
    played = played_frames(frames)
    last = next(ply for ply in range(5, len(played)) if played[ply].turn == "b")
    view = played[last].black
    prior = _random_prior(random.Random(8))
    keep, seeds, strength = 40, 800, 0.5

    def run(seed: int, budget: int, use_prior: bool, defensive: float | None = None) -> tuple[dict[str, float], float]:
        with SearchEngine(False, seed=seed, max_particles=10**7) as engine:
            if defensive is not None:
                engine.set_option("thin_defensive", defensive)

            def before(ply: int) -> None:
                if ply == last:
                    engine.set_option("max_particles", budget)  # only this observation is thinned
                    if use_prior:
                        engine.set_square_prior(prior, strength, 0.0)

            _play_through(engine, moves, played, False, last, before)
            return dict(engine.particles()), engine.stats()["last_thin_mass"]

    exact, mass = run(1, 10**7, True)
    assert (exact, mass) == run(1, 10**7, False) and mass == 1.0  # without thinning the prior is inert
    assert len(exact) > 5 * keep
    scores = {key: _score(key, view, prior, False) for key in exact}
    by_score = sorted(exact, key=scores.get)
    by_weight = sorted(exact, key=exact.get)
    third = len(exact) // 3
    groups = {
        "favoured by the prior": by_score[-third:],
        "disliked by the prior": by_score[:third],
        "heaviest": by_weight[-third:],
        "lightest": by_weight[:third],
        "every other one": by_weight[::2],
    }

    def check(samples: list, normalised: bool, slack: float) -> None:
        for label, subset in groups.items():
            # A stored weight times the thin mass is the weight before renormalisation.
            values = [sum(sample.get(key, 0.0) for key in subset) * (1.0 if normalised else mass) for sample, mass in samples]
            mean = sum(values) / len(values)
            error = (sum((value - mean) ** 2 for value in values) / (len(values) - 1) / len(values)) ** 0.5
            truth = sum(exact[key] for key in subset)
            assert abs(mean - truth) <= 5 * error + slack * truth, (label, normalised, mean, truth, error)

    samples = [run(seed + 1, keep, True) for seed in range(seeds)]  # the default defensive share
    assert all(len(sample) == keep and set(sample) <= set(exact) for sample, _ in samples)
    check(samples, normalised=False, slack=0.02)  # exactly unbiased before renormalisation
    check(samples, normalised=True, slack=0.10)  # and nearly so afterwards, which is what the belief stores
    masses = sorted(mass for _, mass in samples)
    assert 0.7 < masses[len(masses) // 2] < 1.3

    # Without the defensive share this sharp prior keeps only its favourites: the total
    # weight that survives is a fraction of the truth and the stored belief is skewed.
    bare = [run(seed + 1, keep, True, defensive=0.0) for seed in range(200)]
    bare_masses = sorted(mass for _, mass in bare)
    favoured = groups["favoured by the prior"]
    skew = sum(sum(sample.get(key, 0.0) for key in favoured) for sample, _ in bare) / len(bare)
    print(
        f"thin mass (expectation 1): median {masses[len(masses) // 2]:.2f} with the defensive share, "
        f"{bare_masses[len(bare_masses) // 2]:.2f} without; stored weight of the prior's favourite third: exact "
        f"{sum(exact[key] for key in favoured):.3f}, {sum(sum(s.get(key, 0.0) for key in favoured) for s, _ in samples) / seeds:.3f} "
        f"with, {skew:.3f} without"
    )
    assert bare_masses[len(bare_masses) // 2] < 0.8 * masses[len(masses) // 2]

    # The prior decides who survives: its favourites far more often than the rest,
    # and more often than under plain thinning.
    plain = [run(seed + 1, keep, False) for seed in range(200)]

    def survival(group: list[str], runs: list) -> float:
        return sum(key in sample for sample, _ in runs for key in group) / (len(group) * len(runs))

    assert survival(groups["favoured by the prior"], samples) > 2.0 * survival(groups["disliked by the prior"], samples)
    assert survival(groups["favoured by the prior"], samples) > 1.3 * survival(groups["favoured by the prior"], plain)


# --------------------------------------------------------------------------- coverage experiment


def _bucket(ply: int) -> str:
    low, high = next(pair for pair in BUCKETS if pair[0] <= ply <= pair[1])
    return f"{low}+" if high > 10**6 else f"{low}-{high}"


def _coverage_game(task: tuple[int, int, int]) -> dict:
    index, budget, mode = task
    _, kind, strength = MODES[mode]
    name = LONG_POLICIES[index % len(LONG_POLICIES)]
    moves, frames, _, _ = play_reference_game(POLICIES[name], f"prior:{name}:{index}")
    played = played_frames(frames)
    cells: dict[str, Counter] = {}
    totals: Counter = Counter()
    failures = []
    uniform = [math.log(1.0 / 7.0)] * 448
    for white in (True, False):
        with SearchEngine(white, seed=index + 1, max_particles=budget) as engine:
            for ply, frame in enumerate(played):
                # The prior describes the position this observation shows, and is set first:
                # that is the order the bot uses (prior, pending observations, choose).
                if kind == "uniform":
                    engine.set_square_prior(uniform, strength, 0.0)
                elif kind == "informative":
                    engine.set_square_prior(_truthful_prior(frame.board, white), strength, 0.0)
                engine.observe(_view(frame, white))
                problem = engine.check()
                if problem:
                    failures.append(f"game {index} budget {budget} mode {mode} ply {ply}: {problem}")
                    break
                stats = engine.stats()
                truth = engine.weight_of(key_to_fen(frame.key)) > 0
                for cell in (cells.setdefault(_bucket(ply), Counter()), cells.setdefault("all", Counter())):
                    cell["plies"] += 1
                    cell["truth"] += truth
                    cell["particles"] += stats["particles"]
                    cell["ess"] += stats["ess"]
                if (frame.turn == "w") == white:
                    engine.record_move(moves[ply])
            stats = engine.stats()
            for key in ("recoveries", "rebuilds", "thinned", "observations"):
                totals[key] += stats[key]
            totals["degraded_sides"] += stats["degraded"]
            totals["sides"] += 1
    return {"budget": budget, "mode": mode, "cells": cells, "totals": totals, "failures": failures}


def test_coverage_with_an_informative_prior() -> None:
    tasks = [(index, budget, mode) for index in range(GAMES) for budget in BUDGETS for mode in range(len(MODES))]
    if WORKERS <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        results = [_coverage_game(task) for task in tasks]
    else:
        with multiprocessing.get_context("fork").Pool(min(WORKERS, len(tasks))) as pool:
            results = pool.map(_coverage_game, tasks, chunksize=1)
    table: dict = {}
    for result in results:
        entry = table.setdefault((result["budget"], result["mode"]), {"cells": {}, "totals": Counter()})
        entry["totals"] += result["totals"]
        for bucket, cell in result["cells"].items():
            entry["cells"].setdefault(bucket, Counter()).update(cell)
    labels = [_bucket(low) for low, _ in BUCKETS] + ["all"]
    print(f"coverage: {GAMES} games x 2 colours; the informative prior puts {TRUE_CLASS_PROBABILITY} on the true class")
    print("true position among the particles, % of observations:")
    print(f"  {'budget':<7}{'prior':<28}" + "".join(f"{label:>8}" for label in labels) + "   mean ESS  recoveries  rebuilds")
    for (budget, mode), entry in sorted(table.items()):
        row = "".join(
            f"{100 * entry['cells'][label]['truth'] / entry['cells'][label]['plies']:7.1f}%" if label in entry["cells"] else f"{'-':>8}"
            for label in labels
        )
        whole = entry["cells"]["all"]
        print(f"  {budget:<7}{MODES[mode][0]:<28}{row}   {whole['ess'] / whole['plies']:8.0f}  {entry['totals']['recoveries']:10d}  "
              f"{entry['totals']['rebuilds']:8d}")
    if REPORT:
        Path(REPORT).write_text(json.dumps(
            {f"{budget}/{MODES[mode][0]}": {"cells": {k: dict(v) for k, v in entry["cells"].items()}, "totals": dict(entry["totals"])}
             for (budget, mode), entry in sorted(table.items())}, indent=1))
    failures = [failure for result in results for failure in result["failures"]]
    assert not failures, f"{len(failures)} invariant failures; first: {failures[0]}"

    def coverage(budget: int, mode: int) -> float:
        whole = table[(budget, mode)]["cells"]["all"]
        return whole["truth"] / whole["plies"]

    for budget in BUDGETS:
        assert abs(coverage(budget, 1) - coverage(budget, 0)) < 0.03  # a prior that says nothing changes nothing
        assert coverage(budget, 3) > coverage(budget, 0) + 0.05  # one that knows something keeps the truth
        assert coverage(budget, 2) > coverage(budget, 0)


def test_prior_set_before_the_pending_observations_serves_them() -> None:
    """The bot's order: prior, then the observation after my move and the one after theirs, then choose."""
    moves, frames, _, _ = play_reference_game(POLICIES["uniform_safe"], "prior:order")
    played = played_frames(frames)

    def truth_kept(use_prior: bool, seed: int) -> int:
        kept = 0
        with SearchEngine(True, seed=seed, max_particles=30) as engine:
            engine.observe(played[0].white)
            for ply in range(0, min(len(played), 31) - 2, 2):  # White moves at even plies
                engine.set_option("max_depth", 1)
                engine.choose(100.0, 0.01)
                engine.record_move(moves[ply])
                if use_prior:  # the network has seen both pending observations; it describes the later one
                    engine.set_square_prior(_truthful_prior(played[ply + 2].board, True), 1.0, 0.0)
                engine.observe(played[ply + 1].white)
                engine.observe(played[ply + 2].white)
                assert engine.check() == ""
                kept += engine.weight_of(key_to_fen(played[ply + 2].key)) > 0
        return kept

    with_prior = sum(truth_kept(True, seed) for seed in range(1, 9))
    without = sum(truth_kept(False, seed) for seed in range(1, 9))
    print(f"truth kept at White's turns over 8 seeds with 30 particles: {with_prior} with the prior, {without} without")
    assert with_prior > without + 10


# --------------------------------------------------------------------------- check probability


def _check_engine(weights: list[float], fens=CHECKED + UNCHECKED) -> SearchEngine:
    engine = SearchEngine(True, seed=1, max_particles=1000)
    engine.reset(list(fens), weights)
    engine.set_option("max_depth", 2)
    return engine


def test_check_fixture_is_what_it_claims() -> None:
    views = {referee.observation(referee.FowBoard(fen), True) for fen in CHECKED + UNCHECKED}
    assert len(views) == 1  # White cannot tell the four apart
    for fen in CHECKED + UNCHECKED:
        board = referee.FowBoard(fen)
        assert board.is_attacked_by(chess.BLACK, board.king(chess.WHITE)) == (fen in CHECKED)


def test_check_probability_moves_the_in_check_mass_to_the_target() -> None:
    weights = [0.01, 0.03, 0.56, 0.40]
    with _check_engine(weights) as engine:
        stored = engine.particles()
        assert engine.search_weights() == [weight for _, weight in stored]
        _, stats = engine.choose(100.0, LONG)
        assert stats["check_mass"] == pytest.approx(0.04) and "check_target" not in stats
        plain = engine.last_decision()["top"]

        # Strength 0 is bit-identical to no check probability at all.
        engine.set_check_probability(0.9, 0.0)
        assert engine.search_weights() == [weight for _, weight in stored]
        engine.choose(100.0, LONG)
        assert engine.last_decision()["top"] == plain

        for probability, strength in ((0.6, 0.5), (0.6, 1.0), (0.0, 1.0), (1.0, 1.0), (0.01, 0.3)):
            engine.set_check_probability(probability, strength)
            used = engine.search_weights()
            target = (1 - strength) * 0.04 + strength * probability
            assert sum(used) == pytest.approx(1.0)
            assert used[0] + used[1] == pytest.approx(target, abs=1e-6)  # the in-check mass ends at the target
            if 0.0 < target < 1.0:  # inside each group the particles keep their proportions
                assert used[0] / used[1] == pytest.approx(0.01 / 0.03)
                assert used[2] / used[3] == pytest.approx(0.56 / 0.40)
            _, stats = engine.choose(100.0, LONG)
            assert stats["check_mass"] == pytest.approx(0.04) and stats["check_target"] == pytest.approx(target, abs=1e-4)
            assert engine.particles() == stored  # never written back

        engine.set_check_probability(-1.0, 1.0)  # a negative probability clears it
        assert engine.search_weights() == [weight for _, weight in stored]
        engine.set_check_probability(0.6, 1.0)
        engine.record_move("g1f1")  # and so does my next move: it was about this decision
        assert engine.search_weights() == [weight for _, weight in stored]
        for bad in ((1.5, 0.5), (0.5, -0.1), (0.5, 1.5), (float("nan"), 0.5)):
            with pytest.raises(SearchError):
                engine.set_check_probability(*bad)


def test_check_probability_cannot_create_in_check_particles() -> None:
    """No particle has the king attacked: there is nothing to rescale, and the statistics say so."""
    with _check_engine([0.5, 0.5], UNCHECKED) as engine:
        engine.set_check_probability(0.9, 0.5)
        assert engine.search_weights() == [0.5, 0.5]
        _, stats = engine.choose(100.0, LONG)
        assert stats["check_mass"] == 0.0 and stats["check_target"] == pytest.approx(0.45)
    with _check_engine([0.5, 0.5], CHECKED) as engine:  # and none without, likewise
        engine.set_check_probability(0.1, 1.0)
        assert engine.search_weights() == [0.5, 0.5]
        _, stats = engine.choose(100.0, LONG)
        assert stats["check_mass"] == pytest.approx(1.0) and stats["check_target"] == pytest.approx(0.1)


def test_escaping_a_check_is_preferred_once_the_network_raises_its_mass() -> None:
    fens = (CHECKED[0], UNCHECKED[0])

    def loses(fen: str, uci: str) -> bool:
        board = referee.FowBoard(fen)
        board.push_uci(uci)
        return board.is_attacked_by(chess.BLACK, board.king(chess.WHITE))

    legal = [move.uci() for move in referee.fow_moves(referee.FowBoard(fens[0]))]
    escapes = {uci for uci in legal if not loses(fens[0], uci) and not loses(fens[1], uci)}
    assert "d1d5" not in escapes and loses(fens[0], "d1d5") and not loses(fens[1], "d1d5") and escapes
    with _check_engine([0.02, 0.98], fens) as engine:
        uci, stats = engine.choose(100.0, LONG)
        assert uci == "d1d5" and stats["p_loss"] == pytest.approx(0.02)  # the free queen, at a 2% risk
        engine.set_check_probability(0.6, 1.0)
        uci, stats = engine.choose(100.0, LONG)
        assert uci in escapes and stats["p_loss"] == 0.0
        table = {entry["m"]: entry["l"] for entry in engine.last_decision()["top"]}
        assert table["d1d5"] == pytest.approx(0.6, abs=1e-4)
        engine.set_check_probability(0.6, 0.25)  # a weaker pull: 15.5% in check is still too much to ignore
        assert engine.choose(100.0, LONG)[0] in escapes
