#!/usr/bin/env python3
"""The search bot guided by the trained network.

    python -m sprint.bot.hybrid_bot --checkpoint runs/v0/ckpt-best.pt [search_bot options]
    python -m sprint.bot.hybrid_bot --checkpoint model.pt --self-test

Before each search the network (one forward pass, a few milliseconds) supplies

* a prior over this side's legal moves, which the search uses to order moves and
  as a small bonus;
* its guess at where the hidden enemy pieces are, which decides which candidate
  positions the belief keeps and how much they count in this decision;
* the probability that this side is in check right now, which corrects the
  belief when a piece it cannot see is attacking the king.

The network runs before the turn's observations are handed to the belief
(``SearchPlayer.prepare``), so those updates already benefit from it.  If the
network fails the bot plays on with the search alone; if the search library is
missing the network's first choice is played.

``--policy-checkpoint`` names a second network that supplies the move prior alone
(a policy trained further by self-play, whose other heads were left behind); the
belief, check and risk outputs stay with ``--checkpoint``.

``--truth-checkpoint`` names a network whose truth head (see ``sprint.train.model``) rates each move by
the win probability a chess engine would give it on the true board.  The search bot mixes that value with the
engine adviser's for the candidate moves, or decides on it alone without one (``--option truth_weight=W``,
``truth_thin=W``, see ``sprint.bot.search_bot``); without those options the network is loaded and left alone.

``--self-test`` plays the first move of each colour and exits with status 1 if
the network or the search library is not doing its part (for ``build.sh``).
"""
from __future__ import annotations

import argparse
import io
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

import chess
import numpy as np
import torch

from sprint.bot.encoder import LiveEncoder
from sprint.bot.model_io import load_net, predict
from sprint.bot.net_bot import move_scores
from sprint.bot.search_bot import (DEFAULT_MAX_PARTICLES, DEFAULT_THREADS, REPERTOIRES, SearchPlayer, _option, book_for,
                                   load_eval_net, load_eval_weights, load_opponent_former, load_opponent_net,
                                   load_opponent_teams, run_closing)
from sprint.data import features as F
from sprint.search.pywrap import (loaded_libraries, read_eval_net, read_eval_weights, read_opponent_former,
                                  read_opponent_net, read_opponent_teams)
from sprint.starter_rules import FowBoard, fow_moves, observation
from sprint.train.model import FogNet

MIN_SQUARE_PROBABILITY = 1e-6
DEFAULT_GUIDANCE = {"thin_strength": 0.3, "weight_strength": 0.3, "check_strength": 0.5}
SELF_TEST_CLOCK = 30.0
SELF_TEST_SCALE = 0.1  # of the usual thinking time: a quarter of a second per colour


def move_prior(outputs: dict[str, np.ndarray], legal: list[chess.Move], side: chess.Color) -> dict[str, float]:
    """Probability for every legal move (UCI), from the policy and promotion heads."""
    if not legal:
        return {}
    scores = move_scores(outputs, legal, side)
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    return {move.uci(): float(weight) for move, weight in zip(legal, weights)}


def move_risk(outputs: dict[str, np.ndarray], legal: list[chess.Move], side: chess.Color) -> dict[str, float]:
    """For every legal move (UCI), the risk head's chance that it leaves this side's king capturable."""
    risk = outputs["risk"]
    return {move.uci(): float(risk[F.policy_index(move.from_square, move.to_square, side)]) for move in legal}


def move_hang(outputs: dict[str, np.ndarray], legal: list[chess.Move], side: chess.Color) -> dict[str, float]:
    """For every legal move (UCI), the hang head's share of 1000 centipawns that the reply is expected to win."""
    hang = outputs["hang"]
    return {move.uci(): float(hang[F.policy_index(move.from_square, move.to_square, side)]) for move in legal}


def square_log_prior(outputs: dict[str, np.ndarray], side: chess.Color) -> np.ndarray:
    """The belief head as log-probabilities indexed [real board square][class], shape (64, 7)."""
    belief = outputs["belief"] if side == chess.WHITE else outputs["belief"][:, F.FLIP]
    return np.log(np.maximum(belief, MIN_SQUARE_PROBABILITY)).T.copy()


class HybridPlayer(SearchPlayer):
    """``SearchPlayer`` plus a network; either half carries on if the other fails."""

    def __init__(
        self,
        side: chess.Color,
        model: FogNet | None,
        seed: int = 1,
        max_particles: int = DEFAULT_MAX_PARTICLES,
        threads: int = DEFAULT_THREADS,
        budget_scale: float = 1.0,
        options: dict[str, float] | None = None,
        log: TextIO | None = None,
        guidance: dict[str, float] | None = None,
        variety: int = 0,
        eval_weights: Sequence[int] | None = None,
        book: int | None = None,
        opponent_net: tuple | None = None,
        opponent_former: tuple | None = None,
        opponent_teams=None,
        policy_model: FogNet | None = None,
        repertoire: str | None = None,
        eval_net: bytes | None = None,
        eval_net_heavy: bytes | None = None,
        engine_path: str | None = None,
        truth_model: FogNet | None = None,
    ) -> None:
        super().__init__(side, seed, max_particles, threads, budget_scale, options, log, variety, eval_weights, book,
                         opponent_net, opponent_former, opponent_teams, repertoire, eval_net, eval_net_heavy,
                         engine_path)
        self._model = model
        self._policy_model = policy_model if model is not None else None  # the root prior's own network, if any
        self._policy_prior = False  # whether it supplied this turn's prior
        self._truth_model = truth_model if model is not None else None  # the second opinion's network, if any: it needs the encoder
        self._truth: np.ndarray | None = None  # its truth head on this turn, once it has run
        self._encoder: LiveEncoder | None = LiveEncoder(side) if model is not None else None
        self._guidance = {**DEFAULT_GUIDANCE, **(guidance or {})}
        self._clock = 0.0
        self._outputs: dict[str, np.ndarray] | None = None  # the network on this turn, once it has run

    @property
    def network_active(self) -> bool:
        """False once the network is missing or has failed."""
        return self._encoder is not None

    def _drop_network(self, where: str, error: Exception) -> None:
        self._problem(f"network {where}: {error!r}; continuing with search only")
        self._encoder = None
        self._outputs = None
        self._truth = None
        self._policy_prior = False
        if self.engine is None:
            return
        try:  # a square prior stays in force until replaced, and nothing will replace it now
            self.engine.set_square_prior(None)
            self.engine.set_check_probability(None)
        except Exception as clearing:  # noqa: BLE001
            self._problem(f"clearing guidance: {clearing!r}")

    def _network_outputs(self) -> dict[str, np.ndarray] | None:
        """This turn's network outputs (one forward pass per turn), or None without a working network."""
        if self._encoder is None:
            return None
        if self._outputs is None:
            try:
                self._outputs = predict(self._model, self._encoder.inputs(self._clock))
            except Exception as error:  # noqa: BLE001 - the search must go on
                self._drop_network("inference", error)
        return self._outputs

    def _prior_outputs(self, outputs: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], bool]:
        """The outputs the root move prior is read from, and whether they are the policy network's."""
        if self._policy_model is None:
            return outputs, False
        try:
            return predict(self._policy_model, self._encoder.inputs(self._clock)), True
        except Exception as error:  # noqa: BLE001 - the main network's prior is still there
            self._problem(f"policy network: {error!r}; the main network's prior from here on")
            self._policy_model = None
            return outputs, False

    def _second_ready(self) -> bool:
        """Whether there is a truth network and an encoder to read the position for it."""
        return self._truth_model is not None and self._encoder is not None

    def _second_opinion(self, candidates: list[str]) -> dict[str, float] | None:
        """The truth head's win probability for each candidate (one forward pass a turn), or None without a working one.

        A failure is a problem line, and the truth network is given up for the rest of the game.
        """
        if not self._second_ready():
            return None
        try:
            if self._truth is None:
                self._truth = predict(self._truth_model, self._encoder.inputs(self._clock))["truth"]
            values = {uci: float(self._truth[F.policy_index(move.from_square, move.to_square, self.side)])
                      for uci in candidates for move in (chess.Move.from_uci(uci),)}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("the truth head gave a value that is no number")
            return values
        except Exception as error:  # noqa: BLE001 - the engine's values stand alone from here on
            self._problem(f"truth network: {error!r}; without it from here on")
            self._truth_model = None
            self._truth = None
            return None

    def _report_extras(self) -> dict[str, int]:
        """``pnet``: the engine chose this move with the policy network's prior in hand."""
        return {"pnet": 1} if self._policy_prior else {}

    def observe(self, view: str) -> None:
        super().observe(view)
        if self._encoder is not None:
            try:
                self._encoder.observe(view)
            except Exception as error:  # noqa: BLE001
                self._drop_network("observe", error)

    def prepare(self, clock: float) -> None:
        """Hand the network's three outputs to the engine before the belief sees this turn's observations."""
        outputs = self._network_outputs()
        if outputs is None:
            return
        try:
            self.engine.set_square_prior(
                square_log_prior(outputs, self.side), self._guidance["thin_strength"], self._guidance["weight_strength"]
            )
            legal = self.tracker.legal_moves()
            prior_outputs, own = self._prior_outputs(outputs)
            self.engine.set_root_prior(move_prior(prior_outputs, legal, self.side))
            self._policy_prior = own
            if "risk" in outputs:  # counts only with the engine option risk_strength > 0
                self.engine.set_root_risk(move_risk(outputs, legal, self.side))
            if "hang" in outputs:  # likewise, with hang_strength > 0
                self.engine.set_root_hang(move_hang(outputs, legal, self.side))
            self.engine.set_check_probability(outputs["check"], self._guidance["check_strength"])
        except Exception as error:  # noqa: BLE001
            self._drop_network("guidance", error)

    def choose(self, clock: float) -> chess.Move:
        self._clock = clock
        self._outputs = None
        self._truth = None
        self._policy_prior = False
        return super().choose(clock)

    def _fallback(self, legal: list[chess.Move]) -> chess.Move:
        """Without the engine: the network's first choice, and only without both the rule of thumb."""
        self._policy_prior = False  # whatever is played now, the search did not choose it
        outputs = self._network_outputs()
        if outputs is not None:
            try:
                choice = legal[int(move_scores(outputs, legal, self.side).argmax())]
            except Exception as error:  # noqa: BLE001
                self._drop_network("fallback", error)
            else:
                self.fallbacks += 1
                return choice
        return super()._fallback(legal)

    def record(self, move: chess.Move) -> None:
        super().record(move)
        self._outputs = None
        self._truth = None
        if self._encoder is not None:
            try:
                self._encoder.record_move(move)
            except Exception as error:  # noqa: BLE001
                self._drop_network("record", error)


def engine_problems(engine_path: Path | str) -> list[str]:
    """Why the outside engine at ``engine_path`` would give the search no advice; empty when it answers."""
    from sprint.bot.engine_adviser import EngineAdviser

    start = FowBoard()
    key = "".join((start.piece_at(square).symbol() if start.piece_at(square) else "-") for square in chess.SQUARES) + "/w/KQkq/-"
    adviser = EngineAdviser(str(engine_path))
    try:
        advice = adviser.advise([(key, 1.0)], ["e2e4", "g1f3"], seconds=2.0, max_particles=1, nodes=2000)
    finally:
        adviser.close()
    if not advice or set(advice.get("values", {})) != {"e2e4", "g1f3"}:
        return [f"engine: {engine_path} gave no advice on the first move"]
    return []


def self_test(checkpoint: Path, eval_weights: Path | None = None, opponent_net: Path | None = None,
              opponent_former: Path | None = None, opponent_teams: Path | None = None,
              eval_net: Path | None = None, eval_net_heavy: Path | None = None,
              engine_path: Path | str | None = None, truth_checkpoint: Path | None = None) -> list[str]:
    """What would make the bot weaker than intended on this machine; empty when all is well.

    Loads the network (and the evaluation weights, the evaluation net, the opponent network and the truth
    network, if the bot is to use any), then plays the first move of each colour with a short search.
    """
    try:
        model = load_net(checkpoint)
    except Exception as error:  # noqa: BLE001 - reported, not raised
        return [f"network: cannot load {checkpoint.name}: {error!r}"]
    weights: list[int] | None = None
    if eval_weights is not None:
        try:
            weights = read_eval_weights(eval_weights)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"evaluation: cannot use {eval_weights.name}: {error!r}"]
    nets: list[bytes | None] = [None, None]  # the net, and the one for large beliefs
    for which, path in enumerate((eval_net, eval_net_heavy)):
        if path is None:
            continue
        if weights is None:
            return [f"evaluation net: {path.name} is of no use without evaluation weights"]
        try:
            nets[which] = read_eval_net(path)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"evaluation net: cannot use {path.name}: {error!r}"]
    opponent: tuple | None = None
    if opponent_net is not None:
        try:
            opponent = read_opponent_net(opponent_net)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"opponent network: cannot use {opponent_net.name}: {error!r}"]
    former: tuple | None = None
    if opponent_former is not None:
        try:
            former = read_opponent_former(opponent_former)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"opponent former: cannot use {opponent_former.name}: {error!r}"]
    teams = None
    if opponent_teams is not None:
        try:
            teams = read_opponent_teams(opponent_teams)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"opponent teams: cannot use {opponent_teams.name}: {error!r}"]
    truth: FogNet | None = None
    if truth_checkpoint is not None:
        try:
            truth = load_net(truth_checkpoint)
        except Exception as error:  # noqa: BLE001 - reported, not raised
            return [f"truth network: cannot use {truth_checkpoint.name}: {error!r}"]
        if not truth.has_truth:
            return [f"truth network: {truth_checkpoint.name} has no truth head"]
    problems: list[str] = []
    for side in (chess.WHITE, chess.BLACK):
        name = "white" if side else "black"
        board, log = FowBoard(), io.StringIO()
        player = HybridPlayer(side, model, budget_scale=SELF_TEST_SCALE, log=log, eval_weights=weights,
                              opponent_net=opponent, opponent_former=former, opponent_teams=teams, eval_net=nets[0],
                              eval_net_heavy=nets[1], truth_model=truth)
        player.observe(observation(board, side))
        if side == chess.BLACK:
            board.push(chess.Move.from_uci("e2e4"))
            player.observe(observation(board, side))
        move = player.choose(SELF_TEST_CLOCK)
        if move not in fow_moves(board):
            problems.append(f"search: {name} chose {move.uci()}, which is not legal")
        if player.engine is None or player.fallbacks:
            problems.append(f"search: the engine did not choose {name}'s move")
        if not player.network_active:
            problems.append(f"network: it did not guide {name}'s move")
        if truth is not None and player._second_opinion([move.uci()]) is None:  # as the bot asks it: a value for a move
            problems.append(f"truth network: it gave no value for {name}'s move")
        problems.extend(f"{name}: {line}" for line in log.getvalue().splitlines() if "problem" in line)
    if engine_path is not None:
        problems.extend(engine_problems(engine_path))
    return problems


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--policy-checkpoint", type=Path, default=None,
                        help="take the move prior from this network; everything else stays with --checkpoint")
    parser.add_argument("--truth-checkpoint", type=Path, default=None,
                        help="a network with a truth head: a second opinion on the candidate moves (see --option truth_weight)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-particles", type=int, default=DEFAULT_MAX_PARTICLES)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument("--variety", type=int, default=0, help="first moves chosen at random among near-equal ones")
    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see search_bot)")
    parser.add_argument("--book-as", choices=chess.COLOR_NAMES, default=None, help="--book only when playing this colour")
    parser.add_argument("--repertoire", choices=sorted(REPERTOIRES), default=None,
                        help="open with this set-up where the colour has one (see search_bot)")
    parser.add_argument("--engine", default=None, metavar="PATH",
                        help="a UCI chess engine (Stockfish) that may overrule the search's move (see search_bot)")
    parser.add_argument("--option", type=_option, action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--guide", type=_option, action="append", default=[], metavar="NAME=VALUE",
                        help=f"how strongly the network steers the belief; defaults {DEFAULT_GUIDANCE}")
    parser.add_argument("--eval-weights", type=Path, default=None, help="eval.json from sprint.train.tune_eval")
    parser.add_argument("--eval-net", type=Path, default=None,
                        help="net.bin from sprint.train.eval_net, added to the --eval-weights evaluation")
    parser.add_argument("--eval-net-heavy", type=Path, default=None,
                        help="a (smaller) net.bin for beliefs of more particles than --option net_max_particles")
    parser.add_argument("--opponent-net", type=Path, default=None, help="opp.bin from sprint.train.train_opp")
    parser.add_argument("--opponent-former", type=Path, default=None, help="former.bin from sprint.train.train_opp")
    parser.add_argument("--opponent-teams", type=Path, default=None, help="teams.bin: the teams a team-aware opp.bin knows")
    parser.add_argument("--self-test", action="store_true", help="check network and search library, then exit")
    args = parser.parse_args(argv)
    unknown = set(dict(args.guide)) - set(DEFAULT_GUIDANCE)
    if unknown:
        parser.error(f"unknown --guide names: {sorted(unknown)}")
    if (args.eval_net is not None or args.eval_net_heavy is not None) and args.eval_weights is None:
        parser.error("--eval-net needs --eval-weights: the net corrects the tuned evaluation")
    torch.set_num_threads(1)
    if args.self_test:
        problems = self_test(args.checkpoint.expanduser(), args.eval_weights.expanduser() if args.eval_weights else None,
                             args.opponent_net.expanduser() if args.opponent_net else None,
                             args.opponent_former.expanduser() if args.opponent_former else None,
                             args.opponent_teams.expanduser() if args.opponent_teams else None,
                             args.eval_net.expanduser() if args.eval_net else None,
                             args.eval_net_heavy.expanduser() if args.eval_net_heavy else None, args.engine,
                             args.truth_checkpoint.expanduser() if args.truth_checkpoint else None)
        verdict = "passed" if not problems else "failed:" + "".join(f"\n  {problem}" for problem in problems)
        sys.stderr.write(f"[hybrid_bot] self-test {verdict} (search library: {', '.join(loaded_libraries()) or 'none'})\n")
        raise SystemExit(1 if problems else 0)
    try:
        model: FogNet | None = load_net(args.checkpoint.expanduser())
    except Exception as error:  # noqa: BLE001 - a missing model must not forfeit the game
        sys.stderr.write(f"[hybrid_bot] could not load the network ({error!r}); playing with search only\n")
        model = None
    policy_model: FogNet | None = None
    if args.policy_checkpoint is not None and model is not None:
        try:
            policy_model = load_net(args.policy_checkpoint.expanduser())
        except Exception as error:  # noqa: BLE001 - the main network's prior is still there
            sys.stderr.write(f"[hybrid_bot] could not load the policy network ({error!r}); using the main network's\n")
    truth_model: FogNet | None = None
    if args.truth_checkpoint is not None and model is not None:
        try:
            truth_model = load_net(args.truth_checkpoint.expanduser())
            if not truth_model.has_truth:
                raise ValueError("it has no truth head")
        except Exception as error:  # noqa: BLE001 - the bot plays without a second opinion
            sys.stderr.write(f"[hybrid_bot] problem: could not load the truth network ({error!r}); playing without it\n")
            truth_model = None
    eval_weights = load_eval_weights(args.eval_weights, "hybrid_bot")
    eval_net = load_eval_net(args.eval_net, "hybrid_bot")
    eval_net_heavy = load_eval_net(args.eval_net_heavy, "hybrid_bot")
    opponent_net = load_opponent_net(args.opponent_net, "hybrid_bot")
    opponent_former = load_opponent_former(args.opponent_former, "hybrid_bot")
    opponent_teams = load_opponent_teams(args.opponent_teams, "hybrid_bot")
    run_closing(
        lambda side, base, increment: HybridPlayer(
            side, model, seed=args.seed, max_particles=args.max_particles, threads=args.threads,
            budget_scale=args.budget_scale, options=dict(args.option), guidance=dict(args.guide),
            variety=args.variety, eval_weights=eval_weights, book=book_for(args.book, args.book_as, side),
            opponent_net=opponent_net, opponent_former=opponent_former, opponent_teams=opponent_teams,
            policy_model=policy_model, repertoire=args.repertoire, eval_net=eval_net, eval_net_heavy=eval_net_heavy,
            engine_path=args.engine, truth_model=truth_model,
        )
    )


if __name__ == "__main__":
    main()
