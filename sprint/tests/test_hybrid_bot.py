"""The network-guided search bot: prior construction, wiring into the engine, and failure handling."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sprint.bot import hybrid_bot  # noqa: E402
from sprint.bot.encoder import LiveEncoder  # noqa: E402
from sprint.bot.hybrid_bot import HybridPlayer, main, move_prior, self_test, square_log_prior  # noqa: E402
from sprint.bot.model_io import load_net, predict  # noqa: E402
from sprint.starter_rules import FowBoard, observation, run_match  # noqa: E402
from sprint.train.model import FogNet, build_planes  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
START_WHITE = "RNBQKBNRPPPPPPPP----------------????????????????????????????????"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("net") / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
    return path


def test_move_prior_is_a_distribution_over_exactly_the_legal_moves() -> None:
    outputs = {"policy": np.zeros(4096), "promo": np.zeros((4, 64))}
    outputs["policy"][chess.E2 * 64 + chess.E4] = 3.0
    legal = list(chess.Board().pseudo_legal_moves)
    prior = move_prior(outputs, legal, chess.WHITE)
    assert set(prior) == {move.uci() for move in legal}
    assert sum(prior.values()) == pytest.approx(1.0)
    assert max(prior, key=prior.get) == "e2e4"
    assert move_prior(outputs, [], chess.WHITE) == {}


def test_square_prior_is_in_real_board_squares_for_both_colours() -> None:
    belief = np.full((7, 64), 0.01)
    belief[6, chess.E8] = 0.9  # the network (canonical view) puts the enemy king on "e8"
    for side, real_square in ((chess.WHITE, chess.E8), (chess.BLACK, chess.E1)):
        log_prior = square_log_prior({"belief": belief}, side)
        assert log_prior.shape == (64, 7)
        assert log_prior[real_square, 6] == pytest.approx(np.log(0.9))
        assert log_prior[real_square ^ 56, 6] == pytest.approx(np.log(0.01))
    zero = square_log_prior({"belief": np.zeros((7, 64))}, chess.WHITE)
    assert np.isfinite(zero).all()  # a zero probability must not become -inf


class Recorder:
    """Stands in for the engine and records the order in which it is driven."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.square: tuple | None = None
        self.check: tuple | None = None
        self.root_prior: dict[str, float] | None = None

    def set_option(self, name: str, value: float) -> None:
        pass

    def set_square_prior(self, log_prob, thin_strength: float = 0.0, weight_strength: float = 0.0) -> None:
        self.calls.append("square_prior" if log_prob is not None else "clear_square_prior")
        self.square = (None if log_prob is None else np.asarray(log_prob).shape, thin_strength, weight_strength)

    def set_check_probability(self, probability, strength: float = 0.0) -> None:
        self.calls.append("check")
        self.check = (probability, strength)

    def set_root_prior(self, prior) -> None:
        self.calls.append("root_prior")
        self.root_prior = prior

    def set_root_risk(self, risk) -> None:
        self.calls.append("root_risk")

    def set_root_hang(self, hang) -> None:
        self.calls.append("root_hang")

    def observe(self, view: str) -> None:
        self.calls.append("observe")

    def choose(self, clock: float, budget: float) -> tuple[str, dict]:
        self.calls.append("choose")
        return "e2e4", {}

    def record_move(self, uci: str) -> None:
        self.calls.append("record")


def test_the_network_speaks_before_the_belief_sees_the_turns_observations(checkpoint: Path) -> None:
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO(),
                          guidance={"thin_strength": 0.4, "weight_strength": 0.2, "check_strength": 0.6})
    player.engine = Recorder()
    player.observe(START_WHITE)
    assert player.engine.calls == []  # nothing reaches the belief until the clock prompt
    assert player.choose(180.0) == chess.Move.from_uci("e2e4")
    # Everything the network says is in place before the belief moves on, through SearchPlayer.prepare().
    assert player.engine.calls == ["square_prior", "root_prior", "root_risk", "root_hang", "check", "observe", "choose"]
    assert not player.pending
    assert player.engine.square == ((64, 7), 0.4, 0.2)
    assert 0.0 <= player.engine.check[0] <= 1.0 and player.engine.check[1] == 0.6


def test_without_a_network_the_observations_still_reach_the_belief() -> None:
    player = HybridPlayer(chess.WHITE, None, threads=1, log=io.StringIO())
    player.engine = Recorder()
    player.observe(START_WHITE)
    player.choose(180.0)
    assert player.engine.calls == ["observe", "choose"]


def test_the_engine_receives_the_network_prior(checkpoint: Path) -> None:
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), seed=3, threads=1, budget_scale=0.02, log=log)
    player.observe(START_WHITE)
    move = player.choose(180.0)
    assert move in chess.Board().pseudo_legal_moves
    decision = player.engine.last_decision()
    priors = [entry["p"] for entry in decision["top"]]
    assert len(priors) == 20 and sum(priors) == pytest.approx(1.0, abs=1e-6)
    assert max(priors) > min(priors)  # an actual distribution reached the search, not a constant
    assert "problem" not in log.getvalue()


def test_the_engine_receives_the_network_risk_for_every_legal_move(checkpoint: Path) -> None:
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), seed=3, threads=1, budget_scale=0.02, log=io.StringIO())
    player.observe(START_WHITE)
    player.choose(60.0)
    risks = [entry["o"] for entry in player.engine.last_decision()["top"]]
    assert len(risks) == 20 and all(0.0 <= risk <= 1.0 for risk in risks)


def test_a_checkpoint_without_a_risk_head_gives_the_engine_no_risk(tmp_path: Path) -> None:
    state = {name: value for name, value in FogNet(channels=8, blocks=1).state_dict().items()
             if not name.startswith("risk_")}
    path = tmp_path / "old.pt"
    torch.save({"model": state, "config": {"channels": 8, "blocks": 1}}, path)
    player = HybridPlayer(chess.WHITE, load_net(path), seed=3, threads=1, budget_scale=0.02, log=io.StringIO())
    player.observe(START_WHITE)
    player.choose(60.0)
    assert all(entry["o"] == -1.0 for entry in player.engine.last_decision()["top"])


def test_a_broken_network_degrades_to_plain_search(checkpoint: Path) -> None:
    class Exploding(FogNet):
        def forward(self, planes):  # type: ignore[override]
            raise RuntimeError("network blew up")

    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, Exploding(channels=8, blocks=1), seed=3, threads=1, budget_scale=0.02, log=log)
    player.observe(START_WHITE)
    move = player.choose(180.0)
    assert move in chess.Board().pseudo_legal_moves
    assert "continuing with search only" in log.getvalue()
    player.record(move)  # and the game carries on
    assert player.engine is not None
    assert player.engine.particle_count() >= 1  # the belief was still fed the observation


def test_without_the_engine_the_network_chooses_the_move(checkpoint: Path) -> None:
    """A search library that failed to build on the arena host must not reduce the bot to random moves."""
    model = load_net(checkpoint)
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, model, threads=1, log=log)
    player.engine = None
    player.observe(START_WHITE)
    legal = list(chess.Board().pseudo_legal_moves)
    encoder = LiveEncoder(chess.WHITE)
    encoder.observe(START_WHITE)
    prior = move_prior(predict(model, encoder.inputs(180.0)), legal, chess.WHITE)
    move = player.choose(180.0)
    assert move.uci() == max(prior, key=prior.get)
    assert json.loads(log.getvalue().splitlines()[-1])["fallbacks"] == 1  # still counted: the search did not run
    player.record(move)


@pytest.fixture(scope="module")
def policy_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(1)
    path = tmp_path_factory.mktemp("policy") / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
    return path


def _first_move_outputs(model: FogNet) -> dict[str, np.ndarray]:
    encoder = LiveEncoder(chess.WHITE)
    encoder.observe(START_WHITE)
    return predict(model, encoder.inputs(180.0))


def test_a_policy_network_supplies_the_root_prior_and_nothing_else(checkpoint: Path, policy_checkpoint: Path) -> None:
    model, policy_model = load_net(checkpoint), load_net(policy_checkpoint)
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, model, threads=1, log=log, policy_model=policy_model)
    player.engine = Recorder()
    player.observe(START_WHITE)
    player.choose(180.0)
    legal = list(chess.Board().pseudo_legal_moves)
    own, other = _first_move_outputs(model), _first_move_outputs(policy_model)
    assert player.engine.root_prior == pytest.approx(move_prior(other, legal, chess.WHITE))
    assert player.engine.root_prior != pytest.approx(move_prior(own, legal, chess.WHITE))
    assert player.engine.check[0] == pytest.approx(own["check"])  # the rest stays with the main network
    assert json.loads(log.getvalue().splitlines()[-1])["pnet"] == 1  # the move's log line says whose prior it was


def test_without_a_policy_network_the_log_line_is_unchanged(checkpoint: Path) -> None:
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log)
    player.engine = Recorder()
    player.observe(START_WHITE)
    player.choose(180.0)
    assert "pnet" not in json.loads(log.getvalue().splitlines()[-1])


def test_a_broken_policy_network_leaves_the_main_networks_prior(checkpoint: Path) -> None:
    class Exploding(FogNet):
        def forward(self, planes):  # type: ignore[override]
            raise RuntimeError("policy network blew up")

    model = load_net(checkpoint)
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, model, threads=1, log=log, policy_model=Exploding(channels=8, blocks=1))
    player.engine = Recorder()
    player.observe(START_WHITE)
    player.choose(180.0)
    legal = list(chess.Board().pseudo_legal_moves)
    assert player.engine.root_prior == pytest.approx(move_prior(_first_move_outputs(model), legal, chess.WHITE))
    assert player.network_active  # only the second network is given up
    assert "problem: policy network" in log.getvalue()
    assert "pnet" not in json.loads(log.getvalue().splitlines()[-1])


def test_a_move_the_engine_did_not_choose_is_not_marked_as_the_policy_networks(checkpoint: Path,
                                                                                policy_checkpoint: Path) -> None:
    class Failing(Recorder):
        def choose(self, clock: float, budget: float) -> tuple[str, dict]:
            raise RuntimeError("search failed")

    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log,
                          policy_model=load_net(policy_checkpoint))
    player.engine = Failing()
    player.observe(START_WHITE)
    player.choose(180.0)  # the fallback plays the main network's first choice
    line = json.loads(log.getvalue().splitlines()[-1])
    assert line["fallbacks"] == 1 and "pnet" not in line


def test_a_prior_the_engine_refuses_is_not_marked_as_the_policy_networks(checkpoint: Path,
                                                                         policy_checkpoint: Path) -> None:
    class Refusing(Recorder):
        def set_root_prior(self, prior) -> None:
            raise ValueError("not a prior")

    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log,
                          policy_model=load_net(policy_checkpoint))
    player.engine = Refusing()
    player.observe(START_WHITE)
    player.choose(180.0)
    assert "problem: network guidance" in log.getvalue()
    assert "pnet" not in json.loads(log.getvalue().splitlines()[-1])


def test_a_policy_checkpoint_on_the_command_line_guides_a_whole_game(checkpoint: Path, policy_checkpoint: Path,
                                                                      monkeypatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.chdir(REPO)
    bot = [sys.executable, "-m", "sprint.bot.hybrid_bot", "--checkpoint", str(checkpoint), "--policy-checkpoint",
           str(policy_checkpoint), "--seed", "4", "--budget-scale", "0.1"]
    base = [sys.executable, "starter/baseline.py", "--seed", "9"]
    replay = run_match(bot, base, base=30, increment=0.5, max_plies=40)
    assert "failedSide" not in replay, replay.get("reason")
    stderr = replay.get("privateDiagnostics", {}).get("white", "")
    assert "problem" not in stderr and "could not load" not in stderr
    lines = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
    assert lines and all(line.get("pnet") == 1 for line in lines)


def test_variety_reaches_the_search_player(checkpoint: Path) -> None:
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO(), variety=5)
    assert player.variety == 5
    assert HybridPlayer(chess.WHITE, None, threads=1, log=io.StringIO()).variety == 0


def test_a_repertoire_reaches_the_search_player() -> None:
    player = HybridPlayer(chess.BLACK, None, threads=1, log=io.StringIO(), repertoire="slav")
    assert player.setup is not None and player.setup.moves[0] == "c7c6"
    assert HybridPlayer(chess.BLACK, None, threads=1, log=io.StringIO()).setup is None


def test_self_test_passes_with_a_working_bot_and_names_what_is_missing(checkpoint: Path, tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    assert self_test(checkpoint) == []
    problems = self_test(tmp_path / "missing.pt")
    assert len(problems) == 1 and "network" in problems[0]
    monkeypatch.setenv("FOW_SEARCH_LIBRARY", str(tmp_path / "no-such-library.so"))
    problems = self_test(checkpoint)
    assert problems and all("search" in problem for problem in problems)


def test_self_test_refuses_evaluation_weights_fitted_for_other_features(checkpoint: Path, tmp_path: Path) -> None:
    import json

    from sprint.search import pywrap

    good = tmp_path / "eval.json"
    good.write_text(json.dumps({"features": pywrap.eval_layout(), "weights": [16] * pywrap.eval_weight_count()}))
    assert self_test(checkpoint, good) == []
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({"features": ["SOMETHING_ELSE"], "weights": [0]}))
    problems = self_test(checkpoint, stale)
    assert len(problems) == 1 and problems[0].startswith("evaluation:")


def test_self_test_checks_the_opponent_network_file(checkpoint: Path, tmp_path: Path) -> None:
    from sprint.search import pywrap

    good = tmp_path / "opp.bin"
    pywrap.write_opponent_net(good, 4, 4, np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32))
    assert self_test(checkpoint, None, good) == []
    bad = tmp_path / "bad.bin"
    bad.write_bytes(good.read_bytes()[:-8])
    problems = self_test(checkpoint, None, bad)
    assert len(problems) == 1 and problems[0].startswith("opponent network:")


def test_the_player_hands_the_opponent_network_to_the_engine(checkpoint: Path) -> None:
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation

    flat = np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32)
    flat[len(flat) - pywrap.OPP_CLASSES + (12 * 64 + 28)] = np.log(50.0)  # Black's ...e5, from Black's side
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), log=io.StringIO(), options={"prior_floor": 0.0},
                          opponent_net=(4, 4, flat))
    board = FowBoard()
    player.observe(observation(board, chess.WHITE))
    player.choose(60.0)
    player.record(chess.Move.from_uci("a2a3"))
    board.push_uci("a2a3")
    player.observe(observation(board, chess.WHITE))
    board.push_uci("g8f6")
    player.observe(observation(board, chess.WHITE))
    player.choose(60.0)

    def weight(reply: str) -> float:
        line = FowBoard()
        line.push_uci("a2a3")
        line.push_uci(reply)
        return player.engine.weight_of(line.fen())

    assert weight("e7e5") > 10.0 * weight("a7a6")


def test_self_test_flag_sets_the_exit_status(checkpoint: Path, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as passed:
        main(["--checkpoint", str(checkpoint), "--self-test"])
    assert passed.value.code == 0
    with pytest.raises(SystemExit) as failed:
        main(["--checkpoint", str(tmp_path / "missing.pt"), "--self-test"])
    assert failed.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""  # stdout belongs to the protocol
    assert "self-test" in captured.err and "network" in captured.err


def test_a_full_game_against_the_baseline_has_no_failure_or_fallback(checkpoint: Path, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.chdir(REPO)
    bot = [sys.executable, "-m", "sprint.bot.hybrid_bot", "--checkpoint", str(checkpoint), "--seed", "4",
           "--budget-scale", "0.1"]
    base = [sys.executable, "starter/baseline.py", "--seed", "9"]
    for white, black, side in ((bot, base, "white"), (base, bot, "black")):
        replay = run_match(white, black, base=30, increment=0.5, max_plies=200)
        assert "failedSide" not in replay, replay.get("reason")
        stderr = replay.get("privateDiagnostics", {}).get(side, "")
        assert "problem" not in stderr and "[protocol]" not in stderr
        lines = [json.loads(line) for line in stderr.splitlines() if line.startswith("{")]
        assert lines and all(line["fallbacks"] == 0 for line in lines)


# ------------------------------------------------------------------ the truth head at play


def _checkpoint_without(path: Path, *prefixes: str, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    state = {name: value for name, value in FogNet(channels=8, blocks=1).state_dict().items() if not name.startswith(prefixes)}
    torch.save({"model": state, "config": {"channels": 8, "blocks": 1}}, path)
    return path


def test_predict_gives_the_truth_head_as_probabilities_when_the_checkpoint_has_it(checkpoint: Path) -> None:
    model = load_net(checkpoint)
    assert model.has_truth and model.has_risk and model.has_hang
    encoder = LiveEncoder(chess.WHITE)
    encoder.observe(START_WHITE)
    inputs = encoder.inputs(180.0)
    outputs = predict(model, inputs)
    truth = outputs["truth"]
    assert truth.shape == (4096,) and truth.dtype == np.float32 and ((truth >= 0.0) & (truth <= 1.0)).all()
    assert len(np.unique(truth)) > 100  # not a constant
    with torch.no_grad():
        raw = model(build_planes({name: torch.from_numpy(values) for name, values in inputs.items()}))["truth"][0]
    assert np.allclose(truth, torch.sigmoid(raw).numpy())
    assert not np.allclose(truth, outputs["risk"])  # a head of its own, indexed like risk


def test_a_checkpoint_without_a_truth_head_loads_and_predicts_everything_but_it(tmp_path: Path) -> None:
    old = _checkpoint_without(tmp_path / "old.pt", "truth_from.", "truth_to.")
    model = load_net(old)
    assert model.has_truth is False and model.has_risk and model.has_hang
    outputs = predict(model, _first_move_inputs())
    assert set(outputs) == {"risk", "hang", "policy", "promo", "value", "belief", "danger", "check"}  # what it always was
    # Only half a head is not a head, and it is the same as none: both halves are missing or the checkpoint has it.
    half = load_net(_checkpoint_without(tmp_path / "half.pt", "truth_to."))
    assert half.has_truth is False and "truth" not in predict(half, _first_move_inputs())


def test_a_checkpoint_missing_anything_but_an_optional_head_is_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not fit"):
        load_net(_checkpoint_without(tmp_path / "no-policy.pt", "policy_from."))
    torch.manual_seed(0)
    state = FogNet(channels=8, blocks=1).state_dict()
    state["truth_extra.weight"] = torch.zeros(1)
    torch.save({"model": state, "config": {"channels": 8, "blocks": 1}}, tmp_path / "extra.pt")
    with pytest.raises(ValueError, match="does not fit"):
        load_net(tmp_path / "extra.pt")
    assert load_net(_checkpoint_without(tmp_path / "bare.pt", "danger.", "risk_", "hang_", "truth_")).has_truth is False


def _first_move_inputs() -> dict[str, np.ndarray]:
    encoder = LiveEncoder(chess.WHITE)
    encoder.observe(START_WHITE)
    return encoder.inputs(180.0)


@pytest.fixture(scope="module")
def truth_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(2)
    path = tmp_path_factory.mktemp("truth") / "ckpt.pt"
    torch.save({"model": FogNet(channels=8, blocks=1).state_dict(), "config": {"channels": 8, "blocks": 1}}, path)
    return path


class Searching(Recorder):
    """A Recorder whose search has a table of moves to be advised on."""

    def last_decision(self) -> dict:
        return {"top": [{"m": uci, "v": value, "q": value, "p": 0.0, "r": 0, "l": 0.0}
                        # g1f3 further below than KNIGHT_MARGIN: the opening's "knight first" keeps out of these tests
                        for uci, value in (("e2e4", 0.30), ("d2d4", 0.29), ("g1f3", 0.14))]}

    def particles(self) -> list[tuple[str, float]]:
        return [("belief", 1.0)]


def _answering(monkeypatch: pytest.MonkeyPatch, truth_model: FogNet, truth: np.ndarray) -> list[dict]:
    """From now on ``predict`` gives ``truth`` as the truth head of ``truth_model`` (every other network answers as ever);
    the inputs it was asked about."""
    seen: list[dict] = []
    real = hybrid_bot.predict

    def predict_(model: FogNet, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        if model is truth_model:
            seen.append(inputs)
            return {"truth": truth}
        return real(model, inputs)

    monkeypatch.setattr(hybrid_bot, "predict", predict_)
    return seen


def _black_after_e4(**more) -> HybridPlayer:
    player = HybridPlayer(chess.BLACK, **more)
    board = FowBoard()
    player.observe(observation(board, chess.BLACK))
    board.push_uci("e2e4")
    player.observe(observation(board, chess.BLACK))
    return player


def test_a_truth_network_is_kept_only_with_a_network_to_encode_the_position_for_it(checkpoint: Path,
                                                                                    truth_checkpoint: Path) -> None:
    truth = load_net(truth_checkpoint)
    both = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO(), truth_model=truth)
    assert both._second_ready()
    assert not HybridPlayer(chess.WHITE, None, threads=1, log=io.StringIO(), truth_model=truth)._second_ready()
    assert not HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO())._second_ready()
    alone = HybridPlayer(chess.WHITE, None, threads=1, log=io.StringIO(), truth_model=truth)
    alone.observe(START_WHITE)
    assert alone._second_opinion(["e2e4"]) is None
    both.observe(START_WHITE)
    assert both._second_opinion([]) == {} and set(both._second_opinion(["e2e4", "d2d4"])) == {"e2e4", "d2d4"}
    both._encoder = None  # a network that has failed cannot encode: the truth head has nothing to read
    assert not both._second_ready() and both._second_opinion(["e2e4"]) is None


def test_the_truth_head_is_read_at_the_entries_of_the_move_for_white_and_for_black(
    checkpoint: Path, truth_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth_model = load_net(truth_checkpoint)
    truth = np.full(4096, 0.5, dtype=np.float32)
    truth[chess.E2 * 64 + chess.E4], truth[chess.D2 * 64 + chess.D4], truth[chess.G1 * 64 + chess.F3] = 0.9, 0.3, 0.7
    truth[chess.E7 * 64 + chess.E5], truth[chess.D7 * 64 + chess.D5] = 0.1, 0.2  # where a Black move would be if nobody flipped it
    _answering(monkeypatch, truth_model, truth)
    white = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO(), truth_model=truth_model)
    white.observe(START_WHITE)
    values = white._second_opinion(["e2e4", "d2d4", "g1f3", "a2a3"])
    assert values == pytest.approx({"e2e4": 0.9, "d2d4": 0.3, "g1f3": 0.7, "a2a3": 0.5}) and all(type(v) is float for v in values.values())
    black = _black_after_e4(model=load_net(checkpoint), threads=1, log=io.StringIO(), truth_model=truth_model)
    # Black's e7e5, d7d5 and g8f6 are the same squares as White's e2e4, d2d4 and g1f3 once the board is turned round.
    assert black._second_opinion(["e7e5", "d7d5", "g8f6", "a7a6"]) == pytest.approx(
        {"e7e5": 0.9, "d7d5": 0.3, "g8f6": 0.7, "a7a6": 0.5})


def test_the_truth_network_makes_one_forward_pass_a_turn(checkpoint: Path, truth_checkpoint: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    truth_model = load_net(truth_checkpoint)
    seen = _answering(monkeypatch, truth_model, np.full(4096, 0.5, dtype=np.float32))
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=io.StringIO(), truth_model=truth_model)
    player.engine = Recorder()
    player.observe(START_WHITE)
    assert seen == []  # nothing runs until it is asked
    player._second_opinion(["e2e4"])
    player._second_opinion(["e2e4", "d2d4"])
    assert len(seen) == 1 and seen[0]["clock"].shape == (1,)  # one pass for the turn, however often it is asked
    player.choose(60.0)  # a new turn
    player._second_opinion(["e2e4"])
    player._second_opinion(["d2d4"])
    assert len(seen) == 2
    player.record(chess.Move.from_uci("e2e4"))  # the move is made: what was computed is out of date
    board = FowBoard()
    board.push_uci("e2e4")
    player.observe(observation(board, chess.WHITE))
    player._second_opinion(["d2d4"])
    assert len(seen) == 3


def test_a_truth_network_that_fails_is_dropped_for_the_rest_of_the_game_and_the_main_network_stays(checkpoint: Path) -> None:
    class Exploding(FogNet):
        def forward(self, planes):  # type: ignore[override]
            raise RuntimeError("truth network blew up")

    broken = Exploding(channels=8, blocks=1)
    broken.has_truth = True
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, truth_model=broken)
    player.engine = Recorder()
    player.observe(START_WHITE)
    assert player._second_ready()
    assert player._second_opinion(["e2e4"]) is None
    problems = [line for line in log.getvalue().splitlines() if "problem" in line]
    assert len(problems) == 1 and "truth" in problems[0] and "truth network blew up" in problems[0]
    assert not player._second_ready() and player._second_opinion(["e2e4"]) is None  # given up: no second try, no second line
    assert len([line for line in log.getvalue().splitlines() if "problem" in line]) == 1
    assert player.network_active and player.choose(60.0) == chess.Move.from_uci("e2e4")  # the rest carries on


def test_a_truth_network_without_the_head_or_with_values_that_are_no_numbers_is_dropped(checkpoint: Path, tmp_path: Path,
                                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    headless = load_net(_checkpoint_without(tmp_path / "old.pt", "truth_from.", "truth_to."))
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, truth_model=headless)
    player.observe(START_WHITE)
    assert player._second_opinion(["e2e4"]) is None and "problem" in log.getvalue() and not player._second_ready()
    nan_model = load_net(checkpoint)
    _answering(monkeypatch, nan_model, np.full(4096, np.nan, dtype=np.float32))
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, truth_model=nan_model)
    player.observe(START_WHITE)
    assert player._second_opinion(["e2e4"]) is None and "problem" in log.getvalue() and not player._second_ready()


def test_the_truth_network_alone_decides_when_the_option_asks_for_it_and_never_otherwise(
    checkpoint: Path, truth_checkpoint: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    truth_model = load_net(truth_checkpoint)
    truth = np.full(4096, 0.5, dtype=np.float32)
    truth[chess.D2 * 64 + chess.D4] = 0.9  # the search's e2e4 is rated 0.5
    seen = _answering(monkeypatch, truth_model, truth)
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, truth_model=truth_model,
                          options={"truth_weight": 0.3})
    player.engine = Searching()
    player.observe(START_WHITE)
    assert player.choose(180.0) == chess.Move.from_uci("d2d4")
    line = json.loads(log.getvalue().splitlines()[-1])
    assert line["sent"] == "d2d4" and line["fallbacks"] == 0 and len(seen) == 1
    eng = line["eng"]
    assert isinstance(eng.pop("ms"), int) and eng == {"n": 0, "cov": 0.0, "from": "e2e4", "to": "d2d4", "gain": 0.4, "net": 1.0}
    assert "problem" not in log.getvalue()
    for options in ({}, {"truth_weight": 0.0, "truth_thin": 0.5}):  # no weight: the truth network is not even run
        seen.clear()
        log = io.StringIO()
        player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, truth_model=truth_model, options=options)
        player.engine = Searching()
        player.observe(START_WHITE)
        assert player.choose(180.0) == chess.Move.from_uci("e2e4") and seen == []
        assert "eng" not in json.loads(log.getvalue().splitlines()[-1])
    log = io.StringIO()
    player = HybridPlayer(chess.WHITE, load_net(checkpoint), threads=1, log=log, options={"truth_weight": 0.3})  # no truth network
    player.engine = Searching()
    player.observe(START_WHITE)
    assert player.choose(180.0) == chess.Move.from_uci("e2e4") and "eng" not in json.loads(log.getvalue().splitlines()[-1])


def _one_move(arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> list[str]:
    """The bot as a program, through one move of the protocol on the process streams; the stderr lines."""
    monkeypatch.setattr(sys, "stdin", io.StringIO(f"fow\nw 60 1\n{START_WHITE}\n60\n"))
    main(arguments)
    captured = capsys.readouterr()
    assert captured.out.splitlines()[0] == "ready" and captured.out.splitlines()[1].startswith("move ")
    return captured.err.splitlines()


FAST = ["--max-particles", "300", "--threads", "1", "--budget-scale", "0.05", "--option", "max_depth=2"]


def test_a_truth_checkpoint_on_the_command_line_gives_the_search_a_second_opinion(
    checkpoint: Path, truth_checkpoint: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    wanted = ["--checkpoint", str(checkpoint), "--truth-checkpoint", str(truth_checkpoint), "--option", "truth_weight=0.5", *FAST]
    err = _one_move(wanted, monkeypatch, capsys)
    lines = [json.loads(line) for line in err if line.startswith("{")]
    assert len(lines) == 1 and lines[0]["eng"]["net"] == 1.0 and not [line for line in err if "problem" in line]
    err = _one_move(["--checkpoint", str(checkpoint), "--truth-checkpoint", str(truth_checkpoint), *FAST], monkeypatch, capsys)
    assert "eng" not in json.loads(err[-1]) and not [line for line in err if "problem" in line]  # given, but not asked for
    err = _one_move(["--checkpoint", str(checkpoint), *FAST, "--option", "truth_weight=0.5"], monkeypatch, capsys)
    assert "eng" not in json.loads(err[-1])  # asked for, but not given


def test_a_truth_checkpoint_that_cannot_be_used_is_a_problem_line_and_the_bot_plays_without_it(
    checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    headless = _checkpoint_without(tmp_path / "old.pt", "truth_from.", "truth_to.")
    garbage = tmp_path / "garbage.pt"
    garbage.write_bytes(b"not a checkpoint")
    for path, why in ((tmp_path / "missing.pt", "could not load"), (garbage, "could not load"), (headless, "no truth head")):
        err = _one_move(["--checkpoint", str(checkpoint), "--truth-checkpoint", str(path), "--option", "truth_weight=0.5", *FAST],
                        monkeypatch, capsys)
        problems = [line for line in err if line.startswith("[hybrid_bot] problem")]
        assert len(problems) == 1 and "truth" in problems[0] and why in problems[0], (path.name, err)
        assert "eng" not in json.loads(err[-1]) and err[-1].startswith("{")  # it played its move without a second opinion


def test_self_test_checks_the_truth_checkpoint(checkpoint: Path, truth_checkpoint: Path, tmp_path: Path) -> None:
    assert self_test(checkpoint, truth_checkpoint=truth_checkpoint) == []
    problems = self_test(checkpoint, truth_checkpoint=tmp_path / "missing.pt")
    assert len(problems) == 1 and problems[0].startswith("truth network: cannot use missing.pt")
    headless = _checkpoint_without(tmp_path / "old.pt", "truth_from.", "truth_to.")
    problems = self_test(checkpoint, truth_checkpoint=headless)
    assert len(problems) == 1 and problems[0].startswith("truth network:") and "no truth head" in problems[0]
    torch.manual_seed(0)  # a head that loads and gives nothing a bot could use: the self-test asks it for a value
    state = FogNet(channels=8, blocks=1).state_dict()
    state["truth_from.weight"] = torch.full_like(state["truth_from.weight"], float("nan"))
    torch.save({"model": state, "config": {"channels": 8, "blocks": 1}}, tmp_path / "nan.pt")
    problems = self_test(checkpoint, truth_checkpoint=tmp_path / "nan.pt")
    assert problems and all("truth" in problem for problem in problems)


def test_self_test_flag_takes_the_truth_checkpoint(checkpoint: Path, truth_checkpoint: Path, tmp_path: Path,
                                                    capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as passed:
        main(["--checkpoint", str(checkpoint), "--truth-checkpoint", str(truth_checkpoint), "--self-test"])
    assert passed.value.code == 0
    with pytest.raises(SystemExit) as failed:
        main(["--checkpoint", str(checkpoint), "--truth-checkpoint", str(tmp_path / "missing.pt"), "--self-test"])
    assert failed.value.code == 1
    assert "truth network" in capsys.readouterr().err
