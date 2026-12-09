"""The belief must be the exact filter when nothing is thinned, and stay sound when it is.

Run from the repository root (keeps bytecode and pytest caches out of the tree):

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider -rP \
        sprint/tests/test_search_belief.py

Environment:
    FOW_BELIEF_EXACT_GAMES  game windows compared with the brute-force oracle, each for
                            both colours and under each of four opponent models (default 60)
    FOW_BELIEF_GAMES        longer games per particle budget for the invariants (default 16)
    FOW_BELIEF_BUDGETS      particle budgets, comma separated (default 500,2000,5000)
    FOW_BELIEF_WORKERS      worker processes (default min(4, cpu count); 1 = no fork)
    FOW_BELIEF_REPORT       also write the coverage tables to this JSON file

The oracle side (referee boards, brute-force filter, game generators) lives in
sprint/search/testkit.py.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import random
from collections import Counter
from pathlib import Path

import pytest

from sprint.search.pywrap import SearchEngine, SearchError, build_library
from sprint.search.testkit import (
    POLICIES,
    ExactBelief,
    board_at,
    game_goes_on,
    key_to_fen,
    move_kinds,
    play_reference_game,
    played_frames,
    referee,
)

EXACT_GAMES = int(os.environ.get("FOW_BELIEF_EXACT_GAMES", 60))
GAMES = int(os.environ.get("FOW_BELIEF_GAMES", 16))
BUDGETS = tuple(int(item) for item in os.environ.get("FOW_BELIEF_BUDGETS", "500,2000,5000").split(","))
WORKERS = int(os.environ.get("FOW_BELIEF_WORKERS", min(4, os.cpu_count() or 1)))
REPORT = os.environ.get("FOW_BELIEF_REPORT")

PRIORS = ((1.0, 1.0), (4.0, 1.0), (1.0, 3.0), (4.0, 3.0))  # opponent models: (capture weight, check weight)
UNLIMITED = 50_000_000  # particles: never thinned in the exactness windows
MAX_WINDOW_PLIES = 8
MAX_ORACLE_SUCCESSORS = 40_000  # stop a window before the Python side gets slow
WEIGHT_TOLERANCE = 1e-9
EXACT_POLICIES = ("castle", "en_passant", "promotion", "corner_capture", "mixed", "uniform_safe", "king_walk", "uniform")
LONG_POLICIES = ("uniform_safe", "mixed", "castle", "en_passant", "promotion", "corner_capture", "king_walk", "uniform")
BUCKETS = ((0, 9), (10, 19), (20, 39), (40, 79), (80, 159), (160, 10**9))
RARITY = {"castle": 40.0, "en_passant": 40.0, "promotion": 4.0, "capture": 1.0}  # window choice weights
EARLY_PLIES = 3  # observations 0..2 can never need thinning with these budgets
SPOT_CHECK_EVERY = 5  # plies between oracle checks of sampled particles
SPOT_CHECK_PARTICLES = 3
START_WHITE = referee.observation(referee.FowBoard(), True)
START_BLACK = referee.observation(referee.FowBoard(), False)
START_KEY = "RNBQKBNRPPPPPPPP--------------------------------pppppppprnbqkbnr/w/KQkq/-"


@pytest.fixture(scope="session", autouse=True)
def library() -> Path:
    return build_library()


def _map(function, tasks: list) -> list:
    if WORKERS <= 1 or len(tasks) <= 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [function(task) for task in tasks]
    with multiprocessing.get_context("fork").Pool(min(WORKERS, len(tasks))) as pool:
        return pool.map(function, tasks, chunksize=1)


def _view(frame, white: bool) -> str:
    return frame.white if white else frame.black


def _bucket(ply: int) -> str:
    low, high = next(pair for pair in BUCKETS if pair[0] <= ply <= pair[1])
    return f"{low}+" if high > 10**6 else f"{low}-{high}"


# --------------------------------------------------------------------------- (a) exactness


def _difference(engine: SearchEngine, exact: ExactBelief, where: str) -> str | None:
    got, want = dict(engine.particles()), exact.weights()
    if got.keys() != want.keys():
        extra, missing = sorted(set(got) - set(want))[:2], sorted(set(want) - set(got))[:2]
        return f"{where}: {len(got)} particles, oracle has {len(want)}; not in oracle {extra}; missing {missing}"
    worst = max(want, key=lambda key: abs(got[key] - want[key]))
    if abs(got[worst] - want[worst]) > WEIGHT_TOLERANCE:
        return f"{where}: weight {got[worst]!r} != oracle {want[worst]!r} for {worst}"
    problem = engine.check()
    return f"{where}: {problem}" if problem else None


def _exact_side(moves: list[str], played: list, kinds: list, start: int, white: bool, prior: tuple[float, float]) -> dict:
    """Compare belief and oracle from observation ``start`` on, for one colour."""
    result = {"plies": 0, "largest": 1, "kinds": Counter(), "failure": None}
    with SearchEngine(white, seed=7, max_particles=UNLIMITED) as engine:
        engine.set_option("prior_capture_weight", prior[0])
        engine.set_option("prior_check_weight", prior[1])
        floor = engine.get_option("prior_floor")
        board = referee.FowBoard() if start == 0 else board_at(moves, start)
        exact = ExactBelief(white, [board], prior[0], prior[1], floor)
        if start == 0:
            engine.observe(_view(played[0], white))
        else:
            engine.reset([board.fen(en_passant="fen")])
        result["failure"] = _difference(engine, exact, f"ply {start}")
        for ply in range(start + 1, min(len(played), start + 1 + MAX_WINDOW_PLIES)):
            if result["failure"] or exact.cost() > MAX_ORACLE_SUCCESSORS:
                break
            mine = (played[ply - 1].turn == "w") == white
            my_move = moves[ply - 1] if mine else None
            exact.advance(_view(played[ply], white), my_move)
            if mine:
                engine.record_move(my_move)
            engine.observe(_view(played[ply], white))
            result["failure"] = _difference(engine, exact, f"ply {ply} ({'my' if mine else 'their'} {moves[ply - 1]})")
            result["plies"] += 1
            result["largest"] = max(result["largest"], len(exact.states))
            result["kinds"].update(f"{'own' if mine else 'their'}:{kind}" for kind in kinds[ply - 1])
        stats = engine.stats()
        if not result["failure"] and (stats["thinned"] or stats["recoveries"]):
            result["failure"] = f"an exact run thinned or recovered: {stats}"
    return result


def _exact_window(task: tuple[int, float]) -> dict:
    index, prior = task
    seed = f"exact:{index}"
    rng = random.Random(seed)
    name = EXACT_POLICIES[index % len(EXACT_POLICIES)]
    moves, frames, _, _ = play_reference_game(POLICIES[name], seed)
    played = played_frames(frames)
    kinds = move_kinds(moves, frames)
    last = len(played) - 1
    special = [ply for ply, found in enumerate(kinds) if found and ply < last]
    if rng.random() < 0.3 or last < 2:
        start = 0
    elif special:  # a window around a special move, the rare kinds first
        rarity = [max(RARITY[kind] for kind in kinds[ply]) for ply in special]
        start = max(0, rng.choices(special, rarity)[0] - rng.randint(0, 2))
    else:
        start = rng.randint(0, last - 1)
    sides = [_exact_side(moves, played, kinds, start, white, prior) for white in (True, False)]
    failure = next((f"game {seed} ({name}) from ply {start}, {'white' if white else 'black'}, capture and check "
                    f"weights {prior}: {side['failure']}"
                    for white, side in zip((True, False), sides) if side["failure"]), None)
    return {
        "plies": sum(side["plies"] for side in sides),
        "largest": max(side["largest"] for side in sides),
        "kinds": sum((side["kinds"] for side in sides), Counter()),
        "from_start": start == 0,
        "failure": failure,
    }


@pytest.mark.parametrize("prior", PRIORS, ids=["uniform", "captures", "checks", "captures_and_checks"])
def test_particles_equal_the_brute_force_filter(prior: tuple[float, float]) -> None:
    """Whatever the opponent model (capture weight, check weight), the filter is exact."""
    first = PRIORS.index(prior) * EXACT_GAMES  # other windows for every opponent model
    results = _map(_exact_window, [(index, prior) for index in range(first, first + EXACT_GAMES)])
    plies = sum(result["plies"] for result in results)
    kinds = sum((result["kinds"] for result in results), Counter())
    print(
        f"exactness (captures x{prior[0]:g}, checks x{prior[1]:g}): {EXACT_GAMES} game windows x 2 colours, {plies} "
        f"observations compared "
        f"({sum(result['from_start'] for result in results)} windows from the start position), "
        f"largest exact set {max(result['largest'] for result in results)}, special moves inside: {dict(sorted(kinds.items()))}"
    )
    failures = [result["failure"] for result in results if result["failure"]]
    assert not failures, f"{len(failures)} of {EXACT_GAMES} windows differ; first:\n{failures[0]}"
    assert plies >= 4 * EXACT_GAMES
    if EXACT_GAMES >= 60:  # the windows must actually contain the rare moves, in both roles
        wanted = [f"{role}:{kind}" for role in ("own", "their") for kind in ("castle", "en_passant", "promotion", "capture")]
        assert not [name for name in wanted if not kinds[name]], kinds


# --------------------------------------------------------------------------- (b) invariants


def _spot_check(engine: SearchEngine, frame, white: bool, rng: random.Random) -> str | None:
    """A few particles re-checked with the referee instead of the engine."""
    particles = engine.particles()
    for key, weight in rng.sample(particles, min(SPOT_CHECK_PARTICLES, len(particles))):
        board = referee.FowBoard(key_to_fen(key))
        if referee.observation(board, white) != _view(frame, white):
            return f"particle {key} does not reproduce the observation"
        if not game_goes_on(board) or board.turn != (frame.turn == "w") or not weight > 0:
            return f"particle {key}: game over, wrong side to move or bad weight {weight}"
    return None


def _long_game(task: tuple[str, int, int]) -> dict:
    name, index, budget = task
    seed = f"long:{name}:{index}"
    moves, frames, _, _ = play_reference_game(POLICIES[name], seed)
    played = played_frames(frames)
    rng = random.Random(seed)
    cells: dict[str, Counter] = {}
    totals: Counter = Counter()
    failures: list[str] = []
    for white in (True, False):
        with SearchEngine(white, seed=index + 1, max_particles=budget) as engine:
            for ply, frame in enumerate(played):
                engine.observe(_view(frame, white))
                stats = engine.stats()
                problem = engine.check()
                if not problem and stats["particles"] != engine.particle_count():
                    problem = "counter and particle count disagree"
                if not problem and stats["particles"] < 1:
                    problem = "no particles"
                if not problem and ply % SPOT_CHECK_EVERY == 0:
                    problem = _spot_check(engine, frame, white, rng)
                if problem:
                    failures.append(f"game {seed} budget {budget} {'white' if white else 'black'} ply {ply}: {problem}")
                    break
                cell = cells.setdefault(_bucket(ply), Counter())
                truth = engine.weight_of(key_to_fen(frame.key)) > 0
                cell["plies"] += 1
                cell["truth"] += truth
                totals["early"] += ply < EARLY_PLIES
                totals["early_truth"] += truth and ply < EARLY_PLIES
                cell["particles"] += stats["particles"]
                cell["ess"] += stats["ess"]
                cell["sound"] += not stats["degraded"]
                cell["sound_truth"] += truth and not stats["degraded"]
                if (frame.turn == "w") == white:
                    engine.record_move(moves[ply])
            stats = engine.stats()
            totals["sides"] += 1
            totals["observations"] += stats["observations"]
            totals["successors"] += stats["successors"]
            totals["update_seconds"] += stats["update_seconds"]
            totals["degraded_sides"] += stats["degraded"]
            for name_ in ("recoveries", "checkpoint_recoveries", "rebuilds", "inconsistent_rebuilds", "thinned"):
                totals[name_] += stats[name_]
    return {"budget": budget, "cells": cells, "totals": totals, "failures": failures}


def _coverage_table(results: list[dict]) -> dict:
    table: dict = {}
    for budget in BUDGETS:
        cells: dict[str, Counter] = {}
        totals: Counter = Counter()
        for result in (result for result in results if result["budget"] == budget):
            totals += result["totals"]
            for bucket, cell in result["cells"].items():
                cells.setdefault(bucket, Counter()).update(cell)
        table[budget] = {"cells": {bucket: dict(cell) for bucket, cell in cells.items()}, "totals": dict(totals)}
    return table


def _print_table(table: dict) -> None:
    labels = [_bucket(low) for low, _ in BUCKETS]
    print("truth still among the particles, % of observations (mean particles) by ply:")
    print("  budget  " + "".join(f"{label:>16}" for label in labels))
    for budget, entry in table.items():
        row = ""
        for label in labels:
            cell = entry["cells"].get(label)
            row += f"{'-':>16}" if not cell else f"{100 * cell['truth'] / cell['plies']:8.1f}% ({cell['particles'] / cell['plies']:5.0f})"
        print(f"  {budget:<8}{row}")
    for budget, entry in table.items():
        totals = entry["totals"]
        observations = max(1, totals["observations"])
        print(
            f"  budget {budget}: {totals['sides']} game sides, {observations} observations; recoveries "
            f"{totals.get('recoveries', 0)} ({100 * totals.get('recoveries', 0) / observations:.2f}% of observations: "
            f"{totals.get('checkpoint_recoveries', 0)} by checkpoint replay, {totals.get('rebuilds', 0)} rebuilt, "
            f"{totals.get('inconsistent_rebuilds', 0)} inconsistent); sides ending degraded "
            f"{totals.get('degraded_sides', 0)}; {totals['successors'] / max(1e-9, totals['update_seconds']) / 1e6:.2f}M "
            f"successors/s, {1000 * totals['update_seconds'] / observations:.2f} ms per observation"
        )


def test_invariants_hold_in_long_games_with_real_budgets() -> None:
    tasks = [
        (LONG_POLICIES[index % len(LONG_POLICIES)], index, budget) for index in range(GAMES) for budget in BUDGETS
    ]
    results = _map(_long_game, tasks)
    table = _coverage_table(results)
    print(f"invariants: {GAMES} games x {len(BUDGETS)} budgets x 2 colours")
    _print_table(table)
    if REPORT:
        Path(REPORT).write_text(json.dumps(table, indent=1))
    failures = [failure for result in results for failure in result["failures"]]
    assert not failures, f"{len(failures)} game sides broke an invariant; first:\n{failures[0]}"
    for budget, entry in table.items():
        assert entry["totals"]["observations"] > 20 * GAMES
        assert entry["totals"].get("inconsistent_rebuilds", 0) == 0, (budget, entry["totals"])
        # How often the truth survives is reported, not asserted -- except where
        # nothing can have been thinned yet.
        assert entry["totals"]["early_truth"] == entry["totals"]["early"] > 0


# --------------------------------------------------------------------------- (c) recovery


def _starved_game(task: tuple[int, int, int]) -> dict:
    """A game followed with a budget far too small to keep the truth."""
    index, budget, factor = task
    seed = f"starved:{index}"
    moves, frames, _, _ = play_reference_game(POLICIES[LONG_POLICIES[index % len(LONG_POLICIES)]], seed)
    played = played_frames(frames)
    totals: Counter = Counter()
    failures: list[str] = []
    for white in (True, False):
        with SearchEngine(white, seed=index + 1, max_particles=budget) as engine:
            engine.set_option("recovery_factor", factor)
            before = engine.stats()
            for ply, frame in enumerate(played):
                engine.observe(_view(frame, white))
                stats = engine.stats()
                problem = engine.check() or (None if engine.particle_count() >= 1 else "no particles")
                if problem:
                    failures.append(f"game {seed} {'white' if white else 'black'} ply {ply}: {problem}")
                    break
                if stats["checkpoint_recoveries"] > before["checkpoint_recoveries"]:
                    totals["truth_after_replay"] += engine.weight_of(key_to_fen(frame.key)) > 0
                if stats["rebuilds"] > before["rebuilds"] and not stats["degraded"]:
                    failures.append(f"game {seed} ply {ply}: rebuilt but not marked degraded")
                before = stats
                if (frame.turn == "w") == white:
                    engine.record_move(moves[ply])
            stats = engine.stats()
            for name in ("observations", "recoveries", "checkpoint_recoveries", "rebuilds", "inconsistent_rebuilds"):
                totals[name] += stats[name]
            totals["degraded_sides"] += stats["degraded"]
            if stats["recoveries"] != stats["checkpoint_recoveries"] + stats["rebuilds"]:
                failures.append(f"game {seed}: recoveries do not add up: {stats}")
            if stats["degraded"] != (stats["rebuilds"] > 0):
                failures.append(f"game {seed}: degraded flag does not follow rebuilds: {stats}")
    return {"totals": totals, "failures": failures}


@pytest.mark.parametrize(("budget", "factor"), [(4, 8), (4, 4000), (40, 8)])
def test_recovery_ladder_under_a_starved_budget(budget: int, factor: int) -> None:
    games = max(8, GAMES // 2)
    results = _map(_starved_game, [(index, budget, factor) for index in range(games)])
    totals = sum((result["totals"] for result in results), Counter())
    print(f"starved budget {budget}, replay factor {factor}: {games} games x 2 colours -> {dict(sorted(totals.items()))}")
    failures = [failure for result in results for failure in result["failures"]]
    assert not failures, f"{len(failures)} problems; first:\n{failures[0]}"
    assert totals["recoveries"] > 0, "the budget was meant to starve the belief"
    assert totals["inconsistent_rebuilds"] == 0
    if factor >= 1000:  # a replay with a real budget finds the truth again
        assert totals["checkpoint_recoveries"] > 0 and totals["truth_after_replay"] > 0
    else:  # the bottom rung is reached too
        assert totals["rebuilds"] > 0 and totals["degraded_sides"] > 0


def test_unexplainable_observation_is_rebuilt_from_the_view_alone() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["mixed"], "teleport")
    played = played_frames(frames)
    target = next(ply for ply in range(30, len(played) - 1) if played[ply].turn == "w")
    for white in (True, False):
        with SearchEngine(white, seed=3, max_particles=300) as engine:
            engine.observe(START_WHITE if white else START_BLACK)
            assert engine.stats()["degraded"] is False
            if white:
                engine.record_move(moves[0])
            engine.observe(_view(played[1], white))
            # One observation later White is to move again, but the board is 30 plies on.
            engine.observe(_view(played[target], white))
            stats = engine.stats()
            assert stats["rebuilds"] == 1 and stats["degraded"] is True and stats["inconsistent_rebuilds"] == 0
            assert stats["particles"] >= 1 and engine.check() == ""
            for key, _ in engine.particles()[:20]:
                board = referee.FowBoard(key_to_fen(key))
                assert referee.observation(board, white) == _view(played[target], white)
                assert game_goes_on(board)
            # The belief keeps working from the rebuilt set.
            if white:
                engine.record_move(moves[target])
            engine.observe(_view(played[target + 1], white))
            assert engine.particle_count() >= 1 and engine.check() == ""


def test_first_observation_of_a_foreign_position_is_rebuilt() -> None:
    _, frames, _, _ = play_reference_game(POLICIES["mixed"], "foreign")
    frame = next(frame for frame in played_frames(frames)[24:] if frame.turn == "w")
    for white in (True, False):
        with SearchEngine(white, seed=5, max_particles=200) as engine:
            engine.observe(_view(frame, white))
            stats = engine.stats()
            assert stats["degraded"] is True and stats["particles"] >= 1 and engine.check() == ""


def test_own_ply_without_a_recorded_move_is_enumerated() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["uniform_safe"], "unrecorded")
    played = played_frames(frames)
    with SearchEngine(True, seed=1, max_particles=UNLIMITED) as engine:
        for ply in range(5):
            engine.observe(played[ply].white)
            assert engine.check() == ""
            assert engine.weight_of(key_to_fen(played[ply].key)) > 0
            if ply == 0:
                engine.record_move(moves[0])  # the move at ply 2 is deliberately not reported
        assert engine.stats()["unrecorded_own_plies"] == 1 and engine.stats()["recoveries"] == 0


def test_thinning_is_seeded_and_weights_stay_normalised() -> None:
    moves, frames, _, _ = play_reference_game(POLICIES["uniform_safe"], "thinning")
    played = played_frames(frames)[:12]

    def run(seed: int) -> list[tuple[str, float]]:
        with SearchEngine(False, seed=seed, max_particles=64) as engine:
            for ply, frame in enumerate(played):
                engine.observe(frame.black)
                if frame.turn == "b":
                    engine.record_move(moves[ply])
            assert engine.stats()["thinned"] > 0 and engine.particle_count() <= 64
            assert engine.check() == ""
            return engine.particles()

    first, again, other = run(11), run(11), run(12)
    assert first == again
    assert first != other
    assert abs(sum(weight for _, weight in first) - 1.0) < 1e-9 and min(weight for _, weight in first) > 0


def test_thinning_keeps_expected_weights() -> None:
    """Priority sampling: over many seeds a particle's mean weight is its exact weight."""
    moves, frames, _, _ = play_reference_game(POLICIES["uniform_safe"], "unbiased")
    played = played_frames(frames)
    last = next(ply for ply in range(5, len(played)) if played[ply].turn == "b")  # after a move by White
    keep, seeds = 40, 600

    def run(seed: int, budget: int) -> dict[str, float]:
        with SearchEngine(False, seed=seed, max_particles=UNLIMITED) as engine:
            for ply in range(last + 1):
                if ply == last:
                    engine.set_option("max_particles", budget)  # only this observation is thinned
                engine.observe(played[ply].black)
                if played[ply].turn == "b" and ply < last:
                    engine.record_move(moves[ply])
            assert engine.stats()["thinned"] == (budget < UNLIMITED)
            return dict(engine.particles())

    exact = run(1, UNLIMITED)
    assert len(exact) > 5 * keep and max(exact.values()) > 3 * min(exact.values())  # unequal weights
    totals: Counter = Counter()
    for seed in range(seeds):
        sample = run(seed + 1, keep)
        assert len(sample) == keep and set(sample) <= set(exact)
        totals.update(sample)
    # Thinned weights are renormalised to 1, so the estimate is a ratio; its bias is far
    # below the sampling noise checked here.
    for key in sorted(exact, key=exact.get, reverse=True)[:10] + sorted(exact, key=exact.get)[:10]:
        mean, weight = totals[key] / seeds, exact[key]
        kept_share = min(1.0, keep * weight)  # rough inclusion probability
        noise = (weight / max(kept_share, 1e-9)) * (kept_share * (1 - kept_share) / seeds) ** 0.5
        assert abs(mean - weight) <= 5 * noise + 0.1 * weight, (key, mean, weight)
    heavy = sum(exact[key] for key in sorted(exact, key=exact.get, reverse=True)[:50])
    assert sum(totals[key] for key in sorted(exact, key=exact.get, reverse=True)[:50]) / seeds == pytest.approx(heavy, rel=0.05)


def test_default_opponent_model_weights_checks() -> None:
    with SearchEngine(True, seed=1, max_particles=10) as engine:
        assert engine.get_option("prior_capture_weight") == 1.0
        assert engine.get_option("prior_check_weight") == 3.0  # real opponents check far more than chance
        engine.set_option("prior_check_weight", 1.0)
        assert engine.get_option("prior_check_weight") == 1.0


def test_bad_input_is_refused_without_touching_the_belief() -> None:
    with SearchEngine(True, seed=1, max_particles=100) as engine:
        with pytest.raises(SearchError):
            engine.record_move("e2e4")  # nothing observed yet
        engine.observe(START_WHITE)
        for bad in ("", START_WHITE[:-1], START_WHITE + "-", START_WHITE.replace("R", "x", 1)):
            with pytest.raises(SearchError):
                engine.observe(bad)
        with pytest.raises(SearchError):
            engine.record_move("e2e9")
        assert engine.particles() == [(START_KEY, 1.0)]
        engine.record_move("e2e4")
        with pytest.raises(SearchError):
            engine.record_move("d2d4")  # one move per ply
        board = referee.FowBoard()
        board.push_uci("e2e4")
        engine.observe(referee.observation(board, True))
        assert engine.particle_count() == 1 and engine.check() == ""
        with pytest.raises(SearchError):
            engine.record_move("e4e5")  # not my turn
