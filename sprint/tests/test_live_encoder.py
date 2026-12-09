"""The bot must compute, from live observations, exactly the inputs the network was trained on."""
from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np
import pytest

from sprint.bot.encoder import LiveEncoder
from sprint.data import features as F
from sprint.data.build_dataset import encode_game, replay_frames
from sprint.data.replay_store import compact_record

FIXTURES = Path(__file__).parent / "fixtures"
INPUT_FIELDS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply")


def _records() -> list[dict]:
    games = [json.loads(line) for line in (FIXTURES / "games_small.jsonl").read_text().splitlines()]
    return [compact_record(json.loads((FIXTURES / "replay_68254aiz.json").read_text())), *games]


@pytest.mark.parametrize("record", _records(), ids=lambda record: record["id"])
def test_live_inputs_and_legal_moves_match_the_training_encoding(record: dict) -> None:
    frames = list(replay_frames(record["moves"]))
    trained = encode_game(record, game_index=0, teams={})
    encoders = {chess.WHITE: LiveEncoder(chess.WHITE), chess.BLACK: LiveEncoder(chess.BLACK)}
    for ply, uci in enumerate(record["moves"]):
        for side, encoder in encoders.items():
            encoder.observe(frames[ply].white if side else frames[ply].black)
        mover = ply % 2 == 0
        clock = record["clocks"][ply][0 if mover else 1]
        live = encoders[mover].inputs(clock)
        for name in INPUT_FIELDS:
            assert live[name].shape[0] == 1
            assert live[name].dtype == trained[name].dtype, name
            assert np.array_equal(live[name][0], trained[name][ply]), (ply, name)
        assert live["clock"][0] == pytest.approx(trained["clock"][ply], abs=1e-4)

        legal = encoders[mover].legal_moves()
        indices = {F.policy_index(m.from_square, m.to_square, mover) for m in legal}
        start, stop = trained["legal_ptr"][ply], trained["legal_ptr"][ply + 1]
        assert indices == set(trained["legal_flat"][start:stop].tolist()), ply
        move = chess.Move.from_uci(uci)
        assert move in legal
        encoders[mover].record_move(move)


def test_inputs_before_any_observation_is_an_error() -> None:
    with pytest.raises(ValueError):
        LiveEncoder(chess.WHITE).inputs(clock=180.0)
