"""The learned opponent model's input and fitting data against the referee.

    PYTHONDONTWRITEBYTECODE=1 ../.venv/bin/python -m pytest -p no:cacheprovider sprint/tests/test_search_oppnet.py
"""
from __future__ import annotations

import chess
import numpy as np
import pytest

from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation
from sprint.tests.test_search_features import random_game

CODES = 24


def expected_tokens(board: FowBoard, relations: bool = False) -> set[int]:
    """One token per piece from the mover's side: square, kind, and whether the side it is not sees it; with
    ``relations`` also whether the other colour attacks it and whether its own guards it."""
    mover = board.turn
    flip = 0 if mover else 56
    spacing = 4 * CODES if relations else CODES
    views = {True: observation(board, True), False: observation(board, False)}
    tokens = set()
    for square, piece in board.piece_map().items():
        mine = piece.color == mover
        seen = views[not piece.color][square] != "?"
        code = (piece.piece_type - 1) + (6 if seen else 0) if mine else 12 + (piece.piece_type - 1) + (0 if seen else 6)
        if relations:
            code += CODES * board.is_attacked_by(not piece.color, square) + 2 * CODES * board.is_attacked_by(piece.color, square)
        tokens.add((square ^ flip) * spacing + code)
    rights = [board.has_kingside_castling_rights(mover), board.has_queenside_castling_rights(mover),
              board.has_kingside_castling_rights(not mover), board.has_queenside_castling_rights(not mover)]
    return tokens | {64 * spacing + i for i, held in enumerate(rights) if held}


@pytest.mark.parametrize("seed", range(4))
def test_the_tokens_can_say_which_pieces_are_attacked_and_which_are_guarded(seed: int) -> None:
    moves = random_game(seed, 70)
    data = pywrap.game_tokens(moves, relations=True)
    plain = pywrap.game_tokens(moves)
    board = FowBoard()
    for row, uci in enumerate(moves):
        assert {int(t) for t in data["tokens"][row] if t >= 0} == expected_tokens(board, relations=True), (seed, row)
        board.push(chess.Move.from_uci(uci))
    for key in ("legal", "flags", "counts", "played", "quiet", "history"):  # nothing else changes
        assert np.array_equal(data[key], plain[key])


@pytest.mark.parametrize("seed", range(6))
def test_the_fitting_rows_of_a_game_agree_with_the_referee(seed: int) -> None:
    moves = random_game(seed, 70)
    data = pywrap.game_tokens(moves)
    board = FowBoard()
    earlier: list[chess.Move] = []
    for row, uci in enumerate(moves):
        mover = board.turn
        flip = 0 if mover else 56
        assert {int(t) for t in data["tokens"][row] if t >= 0} == expected_tokens(board), (seed, row)
        legal = list(fow_moves(board))
        classes = {(m.from_square ^ flip) * 64 + (m.to_square ^ flip) for m in legal}
        count = int(data["counts"][row])
        listed = [int(c) for c in data["legal"][row][:count]]
        assert set(listed) == classes and len(listed) == len(classes) and all(c == 0xFFFF for c in data["legal"][row][count:])
        played = chess.Move.from_uci(uci)
        assert listed[int(data["played"][row])] == (played.from_square ^ flip) * 64 + (played.to_square ^ flip)
        after = board.copy()
        after.push(played)
        seen_after = observation(after, not mover)
        assert bool(data["quiet"][row]) == (seen_after == observation(board, not mover))
        for move in legal:
            index = listed.index((move.from_square ^ flip) * 64 + (move.to_square ^ flip))
            flag = int(data["flags"][row][index])
            other = board.copy()
            other.push(move)
            if move.promotion in (None, chess.QUEEN):
                assert bool(flag & 1) == (observation(other, not mover) == seen_after), (seed, row, move)
            assert bool(flag & 2) == (board.piece_at(move.to_square) is not None or board.is_en_passant(move))
        want = [-1, -1, -1, -1]
        if len(earlier) >= 2:
            want[:2] = [earlier[-2].from_square ^ flip, earlier[-2].to_square ^ flip]
        if earlier:
            want[2:] = [earlier[-1].from_square ^ flip, earlier[-1].to_square ^ flip]
        assert [int(v) for v in data["history"][row]] == want
        earlier.append(played)
        board.push(played)


def test_the_hand_written_model_comes_along_when_weights_are_given() -> None:
    moves = random_game(3, 40)
    weights = [16 * 100] * pywrap.eval_weight_count()
    data = pywrap.game_tokens(moves, weights, strength=0.0, capture_weight=3.0, check_weight=1.0, castle_weight=1.0)
    for row in range(len(moves)):
        count = int(data["counts"][row])
        hand, flags = data["hand"][row][:count], data["flags"][row][:count]
        quiet = hand[(flags & 2) == 0]
        assert count > 0 and np.all(hand > 0) and np.all(data["hand"][row][count:] == 0)
        if len(quiet) and np.any(flags & 2):  # captures weigh three times a quiet move (promotions share a class)
            assert hand[(flags & 2) != 0].min() >= 3.0 * quiet.min() - 1e-4


# --------------------------------------------------------------------------- the network itself


def _random_net(first: int = 48, second: int = 40, seed: int = 0):
    import torch

    from sprint.train.train_opp import OppModel

    torch.manual_seed(seed)
    model = OppModel(first, second, history=False)
    with torch.no_grad():  # biases off zero, so that a forgotten one shows
        for parameter in (model.bias1, model.dense.bias, model.out.bias):
            parameter.normal_(std=0.3)
    return model, (first, second, model.flat())


def test_the_library_scores_moves_as_the_trained_model_does() -> None:
    import torch

    from sprint.train.train_opp import TOKENS

    model, net = _random_net()
    for seed in range(3):
        moves = random_game(seed, 60)
        data = pywrap.game_tokens(moves)
        board = FowBoard()
        for row, uci in enumerate(moves):
            count = int(data["counts"][row])
            classes = [int(c) for c in data["legal"][row][:count]]
            tokens = torch.from_numpy(data["tokens"][row:row + 1].astype(np.int64))
            tokens = torch.where(tokens < 0, torch.full_like(tokens, TOKENS), tokens)
            with torch.no_grad():
                wanted = model(tokens, None)[0, classes].numpy()
            got = np.asarray(pywrap.opp_scores(board.fen(), net, classes))
            assert np.allclose(got, wanted, atol=2e-4), (seed, row, float(np.abs(got - wanted).max()))
            board.push(chess.Move.from_uci(uci))


def test_a_network_file_survives_the_round_trip_and_a_wrong_one_is_refused(tmp_path) -> None:
    _, (first, second, flat) = _random_net(8, 6)
    path = tmp_path / "opp.bin"
    pywrap.write_opponent_net(path, first, second, flat)
    read = pywrap.read_opponent_net(path)
    assert read[:2] == (8, 6) and np.array_equal(read[2], flat)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(pywrap.SearchError):
        pywrap.read_opponent_net(path)
    path.write_bytes(b"nonsense")
    with pytest.raises(pywrap.SearchError):
        pywrap.read_opponent_net(path)
    with pytest.raises(pywrap.SearchError):
        pywrap.write_opponent_net(path, 8, 6, flat[:-1])


def _favouring(uci: str, mover_white: bool, odds: float, first: int = 4, second: int = 4):
    """A network that knows nothing but likes one move `odds` times as much as any other."""
    flat = np.zeros(pywrap.opp_flat_size(first, second), dtype=np.float32)
    move = chess.Move.from_uci(uci)
    flip = 0 if mover_white else 56
    flat[len(flat) - pywrap.OPP_CLASSES + (move.from_square ^ flip) * 64 + (move.to_square ^ flip)] = np.log(odds)
    return first, second, flat


def test_the_belief_weights_hidden_moves_by_the_network() -> None:
    def ratio(net, sharpness: float | None = None) -> float:
        """Belief weight of ...e5 over ...a6 after 1.a3 and a black move White does not see."""
        engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=1000)
        for name, value in (("prior_capture_weight", 1.0), ("prior_check_weight", 1.0), ("prior_floor", 0.0)):
            engine.set_option(name, value)
        engine.set_opponent_net(net)
        if sharpness is not None:
            engine.set_option("prior_net", sharpness)
            assert engine.get_option("prior_net") == sharpness
        board = FowBoard()
        engine.observe(observation(board, chess.WHITE))
        engine.record_move("a2a3")
        board.push_uci("a2a3")
        engine.observe(observation(board, chess.WHITE))
        board.push_uci("g8f6")
        engine.observe(observation(board, chess.WHITE))

        def weight(reply: str) -> float:
            line = FowBoard()
            line.push_uci("a2a3")
            line.push_uci(reply)
            return engine.weight_of(line.fen())

        return weight("e7e5") / weight("a7a6")

    likes_e5 = _favouring("e7e5", mover_white=False, odds=10.0)
    assert ratio(None) == pytest.approx(1.0)
    assert ratio(likes_e5) == pytest.approx(10.0, rel=1e-3)
    assert ratio(likes_e5, sharpness=0.5) == pytest.approx(10.0 ** 0.5, rel=1e-3)
    assert ratio(likes_e5, sharpness=0.0) == pytest.approx(1.0)  # switched off: the hand-written model again


def test_a_network_of_the_wrong_size_is_refused_and_the_engine_plays_on() -> None:
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100)
    first, second, flat = _favouring("e7e5", False, 10.0)
    with pytest.raises(pywrap.SearchError):
        engine.set_opponent_net((first, second + 1, flat))
    engine.observe(observation(FowBoard(), chess.WHITE))
    move, _ = engine.choose(1.0, 0.2)
    assert chess.Move.from_uci(move) in FowBoard().pseudo_legal_moves


def test_the_search_can_ask_the_network_what_an_opponent_does_about_a_hidden_check() -> None:
    # Qd3-d8 checks the king on g8 from a square Black does not see and drops the knight on h7.  A network
    # sure that Black plays ...Kxh7 (which also steps out of the check) leaves nothing to hope for; one sure
    # that Black plays ...a6 has the king stay where the queen takes it.
    fen = "6k1/pbp2ppN/8/q7/8/3QP3/5PPP/6K1 w - - 0 1"

    def value(net, **options: float) -> float:
        engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100)
        engine.reset([fen])
        for name, number in {"max_depth": 2, "prior_floor": 0.0, **options}.items():
            engine.set_option(name, number)
        engine.set_opponent_net(net)
        engine.choose(100.0, 60.0)
        return next(entry["v"] for entry in engine.last_decision()["top"] if entry["m"] == "d3d8")

    escapes = _favouring("g8h7", mover_white=False, odds=1e6)
    sleeps = _favouring("a7a6", mover_white=False, odds=1e6)
    plain = value(escapes, trust=1.0)                        # the network is in the belief only
    assert value(sleeps, trust=1.0) == pytest.approx(plain, abs=1e-6)
    assert value(sleeps, trust=1.0, reply_net=1.0) > 0.99    # the king stays: I take it
    assert value(escapes, trust=1.0, reply_net=1.0) < plain  # no stray replies to hope for
    assert value(sleeps, trust=0.0, reply_net=1.0) == pytest.approx(value(escapes, trust=0.0), abs=1e-6)  # trust 0: minimax


def test_mirrored_fitting_rows_are_the_mirrored_position() -> None:
    import torch

    from sprint.train.train_opp import TOKENS, OppModel, batch_scores

    torch.manual_seed(0)
    model = OppModel(16, 16, history=False)
    start = "4k3/8/8/8/8/8/3P4/1N2K3 w - - 0 1"          # nobody can castle
    mirrored = "3k4/8/8/8/8/8/4P3/3K2N1 w - - 0 1"       # the same with the files reversed
    rows = {}
    for name, fen in (("plain", start), ("mirror", mirrored)):
        board = FowBoard(fen)
        moves = sorted(fow_moves(board), key=lambda m: m.uci())
        tokens = sorted(expected_tokens(board))
        rows[name] = (tokens + [-1] * (36 - len(tokens)), [m.from_square * 64 + m.to_square for m in moves])
    width = len(rows["plain"][1])
    data = {
        "tokens": torch.tensor([rows["plain"][0]], dtype=torch.int16),
        "history": torch.full((1, 4), -1, dtype=torch.int16),
        "legal": torch.tensor([rows["plain"][1] + [0xFFFF] * (128 - width)], dtype=torch.int32),
        "team": torch.zeros(1, dtype=torch.long),
    }
    with torch.no_grad():
        flipped, _ = batch_scores(model, data, torch.tensor([0]), mirror=1.0)
        tokens = torch.tensor([rows["mirror"][0]])
        direct = model(torch.where(tokens < 0, torch.full_like(tokens, TOKENS), tokens), None)[0]
    # move k of the plain position, mirrored, is the move (from ^ 7, to ^ 7) of the mirrored position
    for k, cls in enumerate(rows["plain"][1]):
        twin = ((cls >> 6) ^ 7) * 64 + ((cls & 63) ^ 7)
        assert twin in rows["mirror"][1]
        assert float(flipped[0, k]) == pytest.approx(float(direct[twin]), abs=1e-5)


def test_a_network_with_the_attacked_and_guarded_codes_is_told_apart_by_its_size() -> None:
    import torch

    from sprint.train import train_opp

    train_opp.use_codes(96)
    try:
        torch.manual_seed(1)
        model = train_opp.OppModel(24, 20, history=False)
        net = (24, 20, model.flat())
        assert net[2].size == pywrap.opp_flat_size(24, 20, relations=True)
        moves = random_game(5, 50)
        data = pywrap.game_tokens(moves, relations=True)
        board = FowBoard()
        for row, uci in enumerate(moves):
            count = int(data["counts"][row])
            classes = [int(c) for c in data["legal"][row][:count]]
            tokens = torch.from_numpy(data["tokens"][row:row + 1].astype(np.int64))
            tokens = torch.where(tokens < 0, torch.full_like(tokens, train_opp.TOKENS), tokens)
            with torch.no_grad():
                wanted = model(tokens, None)[0, classes].numpy()
            got = np.asarray(pywrap.opp_scores(board.fen(), net, classes))
            assert np.allclose(got, wanted, atol=2e-4), (row, float(np.abs(got - wanted).max()))
            board.push(chess.Move.from_uci(uci))
    finally:
        train_opp.use_codes(24)


# --------------------------------------------------------------------------- the larger model


def _random_former(width: int = 32, layers: int = 2, seed: int = 0):
    import torch

    from sprint.train.train_opp import PieceModel

    torch.manual_seed(seed)
    model = PieceModel(width, layers, heads=4, key=16, expand=2).eval()
    with torch.no_grad():
        for parameter in model.parameters():   # nothing left at its zero or one start, so that a mix-up shows
            parameter.add_(0.1 * torch.randn_like(parameter))
        model.embed.weight[-1].zero_()
    return model, (model.shape(), model.flat())


def test_the_library_runs_the_larger_model_as_trained() -> None:
    import torch

    from sprint.train.train_opp import TOKENS

    model, former = _random_former()
    for seed in range(3):
        moves = random_game(seed, 60)
        data = pywrap.game_tokens(moves)
        board = FowBoard()
        for row, uci in enumerate(moves):
            mover = board.turn
            flip = 0 if mover else 56
            legal = sorted({m.uci()[:4] for m in fow_moves(board)})
            tokens = torch.from_numpy(data["tokens"][row:row + 1].astype(np.int64))
            tokens = torch.where(tokens < 0, torch.full_like(tokens, TOKENS), tokens)
            with torch.no_grad():
                scores = model(tokens)[0]
            wanted = [float(scores[(chess.parse_square(u[:2]) ^ flip) * 64 + (chess.parse_square(u[2:]) ^ flip)]) for u in legal]
            ucis = [u + ("q" if chess.Move.from_uci(u + "q") in fow_moves(board) else "") for u in legal]
            got = pywrap.former_scores(board.fen(), former, ucis)
            assert np.allclose(got, wanted, atol=5e-4), (seed, row, float(np.abs(np.asarray(got) - np.asarray(wanted)).max()))
            board.push(chess.Move.from_uci(uci))


def test_a_former_file_survives_the_round_trip(tmp_path) -> None:
    _, (shape, flat) = _random_former(16, 1)
    path = tmp_path / "former.bin"
    pywrap.write_opponent_former(path, shape, flat)
    read_shape, read_flat = pywrap.read_opponent_former(path)
    assert read_shape == shape and np.array_equal(read_flat, flat)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(pywrap.SearchError):
        pywrap.read_opponent_former(path)


def test_the_belief_asks_the_larger_model_about_its_heaviest_particles() -> None:
    import torch

    # A former whose target-square table likes e5 (from Black's side: e4, square 28) and a plain network that
    # knows nothing: the belief follows the former for as many parents as prior_close allows.
    model, (shape, flat) = _random_former(16, 1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.norm.weight.fill_(1.0)
        for layer in model.encoder.layers:
            layer.norm1.weight.fill_(1.0)
            layer.norm2.weight.fill_(1.0)
        model.origin.bias.fill_(1.0)            # every piece's vector: all ones
        model.square[28].fill_(1.0)             # and the square e4 (their e5) answers it
    former = (model.shape(), model.flat())
    blank = (4, 4, np.zeros(pywrap.opp_flat_size(4, 4), dtype=np.float32))

    def ratio(close: int | None) -> float:
        engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=1000)
        for name, value in (("prior_capture_weight", 1.0), ("prior_check_weight", 1.0), ("prior_floor", 0.0)):
            engine.set_option(name, value)
        engine.set_opponent_net(blank)
        engine.set_opponent_former(former)
        if close is not None:
            engine.set_option("prior_close", close)
        board = FowBoard()
        engine.observe(observation(board, chess.WHITE))
        engine.record_move("a2a3")
        board.push_uci("a2a3")
        engine.observe(observation(board, chess.WHITE))
        board.push_uci("g8f6")
        engine.observe(observation(board, chess.WHITE))

        def weight(reply: str) -> float:
            line = FowBoard()
            line.push_uci("a2a3")
            line.push_uci(reply)
            return engine.weight_of(line.fen())

        return weight("e7e5") / weight("a7a6")

    key = model.shape()[4]
    assert ratio(None) == pytest.approx(np.exp(key ** 0.5), rel=1e-3)   # scale * (ones . ones) = sqrt(key)
    assert ratio(0) == pytest.approx(1.0)                               # no closer look: the blank network


def test_a_context_vector_is_added_to_the_first_layer() -> None:
    import torch

    from sprint.train.train_opp import TOKENS, OppModel

    torch.manual_seed(2)
    model = OppModel(24, 20, history=False, teams=True)
    net = (24, 20, model.flat())
    moves = random_game(7, 40)
    data = pywrap.game_tokens(moves)

    def belief_ratio(team: int | None) -> tuple[float, float]:
        """(belief weight of ...e5 over ...a6 after 1.a3, what the model itself gives)."""
        engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=1000)
        for name, value in (("prior_capture_weight", 1.0), ("prior_check_weight", 1.0), ("prior_floor", 0.0)):
            engine.set_option(name, value)
        engine.set_opponent_net(net)
        if team is not None:
            engine.set_opponent_context(model.team.weight[team].detach().numpy())
        board = FowBoard()
        engine.observe(observation(board, chess.WHITE))
        engine.record_move("a2a3")
        board.push_uci("a2a3")
        row = pywrap.game_tokens(["a2a3", "e7e5"])
        tokens = torch.from_numpy(row["tokens"][1:2].astype(np.int64))
        tokens = torch.where(tokens < 0, torch.full_like(tokens, TOKENS), tokens)
        with torch.no_grad():
            scores = model(tokens, None, None if team is None else torch.tensor([team]))[0]
        wanted = float(torch.exp(scores[12 * 64 + 28] - scores[8 * 64 + 16]))   # e7e5 and a7a6 from Black's side
        engine.observe(observation(board, chess.WHITE))
        board.push_uci("g8f6")
        engine.observe(observation(board, chess.WHITE))

        def weight(reply: str) -> float:
            line = FowBoard()
            line.push_uci("a2a3")
            line.push_uci(reply)
            return engine.weight_of(line.fen())

        return weight("e7e5") / weight("a7a6"), wanted

    for team in (None, 3, 17):
        got, wanted = belief_ratio(team)
        assert got == pytest.approx(wanted, rel=2e-3), team
    assert belief_ratio(3)[0] != pytest.approx(belief_ratio(17)[0], rel=1e-3)
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=10)
    engine.set_opponent_net(net)
    with pytest.raises(pywrap.SearchError):
        engine.set_opponent_context([0.0] * 5)   # not the network's width


def test_the_belief_weighs_who_the_opponent_is_by_what_it_then_sees() -> None:
    # A network of two units: the first team's vector lights the unit that likes ...d5, the second team's the unit
    # that likes ...a6, "anybody else" neither.  After 1.e4 a pawn appears on d5: only ...d5 explains it.
    liking = 2.0
    first = second = 2
    flat = np.zeros(pywrap.opp_flat_size(first, second), dtype=np.float32)
    dense = pywrap.OPP_TOKENS * first + first
    flat[dense + 0], flat[dense + 3] = 1.0, 1.0                       # the second layer copies the first
    out = dense + second * first + second
    flat[out + (11 * 64 + 27) * second + 0] = liking                  # ...d7d5 from Black's side, first unit
    flat[out + (8 * 64 + 16) * second + 1] = liking                   # ...a7a6, second unit
    teams = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=np.float32)

    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=1000)
    engine.set_option("prior_floor", 0.0)
    engine.set_opponent_net((first, second, flat))
    engine.set_opponent_teams(teams)
    assert engine.opponent_evidence() == []
    board = FowBoard()
    engine.observe(observation(board, chess.WHITE))
    engine.record_move("e2e4")
    board.push_uci("e2e4")
    engine.observe(observation(board, chess.WHITE))
    assert engine.opponent_evidence() == []                           # my own move says nothing about them
    board.push_uci("d7d5")
    engine.observe(observation(board, chess.WHITE))
    evidence = engine.opponent_evidence()
    moves = len(list(fow_moves(FowBoard("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"))))
    assert len(evidence) == 3
    assert evidence[0] - evidence[1] == pytest.approx(liking, abs=1e-4)
    assert evidence[0] - evidence[2] == pytest.approx(np.log(np.exp(liking) / (np.exp(liking) + moves - 1) * moves), abs=1e-4)
    # an unseen move tells the three apart no further: every hypothesis explains "nothing seen" almost equally
    engine.record_move("a2a3")
    board.push_uci("a2a3")
    engine.observe(observation(board, chess.WHITE))
    board.push_uci("h7h6")
    engine.observe(observation(board, chess.WHITE))
    later = engine.opponent_evidence()
    assert abs((later[0] - later[1]) - (evidence[0] - evidence[1])) < 0.5
    engine.set_opponent_teams(None)
    engine.set_option("evidence_parents", 0)
    assert engine.get_option("evidence_parents") == 0


# --------------------------------------------------------------------------- the search against likely replies

# d2-d3 opens the bishop's line to the rook on h6, which cannot move; Black does not see the bishop.
# Only ...g5 (shutting the line) saves the rook.
TRAPPED_ROOK = "k7/7p/6pr/7p/7P/8/3P4/2B3K1 w - - 0 1"


def _certain_of(uci: str, mover_white: bool, liking: float = 9.0):
    """A one-unit network that is all but sure of one reply."""
    flat = np.zeros(pywrap.opp_flat_size(1, 1), dtype=np.float32)
    bias1 = pywrap.OPP_TOKENS
    flat[bias1] = 1.0                 # the unit is always on
    flat[bias1 + 1] = 1.0             # and the second layer passes it through
    move = chess.Move.from_uci(uci)
    flip = 0 if mover_white else 56
    flat[bias1 + 3 + ((move.from_square ^ flip) * 64 + (move.to_square ^ flip))] = liking
    return 1, 1, flat


def _threat_table(net, **options: float) -> tuple[str, dict]:
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset([TRAPPED_ROOK])
    for name, value in {"max_depth": 3, "trust": 0.0, "unaware": 0.0, "prior_bonus": 0.0, **options}.items():
        engine.set_option(name, value)
    engine.set_opponent_net(net)
    uci, _ = engine.choose(100.0, 30.0)
    return uci, {entry["m"]: entry for entry in engine.last_decision()["top"]}


def test_a_move_gains_what_the_likely_replies_leave_on_the_table() -> None:
    sleeps = _certain_of("a8b8", mover_white=False)      # a king move: the rook stays where the bishop takes it
    parries = _certain_of("g6g5", mover_white=False)     # the one move that saves it
    _, plain = _threat_table(sleeps)
    assert all(entry["x"] == 0.0 for entry in plain.values())               # off unless asked for
    chosen, hopeful = _threat_table(sleeps, expect=1.0)
    assert hopeful["d2d3"]["x"] > 0.3                                       # most of a rook, in utility
    assert hopeful["d2d3"]["q"] == pytest.approx(plain["d2d3"]["q"] + hopeful["d2d3"]["x"], abs=1e-3)
    assert chosen in ("d2d3", "d2d4")                                       # either pawn move opens the line
    _, sober = _threat_table(parries, expect=1.0)
    assert sober["d2d3"]["x"] < 0.05                                        # an opponent that parries leaves nothing
    _, half = _threat_table(sleeps, expect=0.5)
    assert half["d2d3"]["q"] == pytest.approx(plain["d2d3"]["q"] + 0.5 * half["d2d3"]["x"], abs=1e-3)


# --------------------------------------------------------------------------- what I will not see coming

# Black's bishop can come to g7 unseen and take the rook on d4 the move after; on d1 the rook is out of its reach.
LOOSE_ROOK = "5bk1/5p1p/6p1/8/3R4/8/6PP/6K1 w - - 0 1"


def _blind_table(net, **options: float) -> tuple[str, dict]:
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset([LOOSE_ROOK])
    settings = {"max_depth": 3, "trust": 0.0, "unaware": 0.0, "prior_bonus": 0.0, "blind_moves": 64,
                "blind_surprise": 0.0, **options}
    for name, value in settings.items():
        engine.set_option(name, value)
    engine.set_opponent_net(net)
    uci, _ = engine.choose(100.0, 30.0)
    return uci, {entry["m"]: entry for entry in engine.last_decision()["top"]}


def test_a_move_loses_what_an_unseen_reply_would_threaten() -> None:
    comes = _certain_of("f8g7", mover_white=False)       # the bishop takes the long diagonal
    stays = _certain_of("g8h8", mover_white=False)       # a king move: nothing is threatened
    _, plain = _blind_table(comes)
    assert all(entry["b"] == 0.0 for entry in plain.values())               # off unless asked for
    chosen, wary = _blind_table(comes, blind=1.0)
    assert wary["g1h1"]["b"] > 0.3                                          # the rook stays: most of a rook at stake
    assert wary["d4d1"]["b"] < 0.02                                         # out of the bishop's reach
    assert wary["g1h1"]["q"] == pytest.approx(plain["g1h1"]["q"] - wary["g1h1"]["b"], abs=1e-3)
    assert wary[chosen]["b"] < 0.02                                         # and the choice goes to a safe move
    _, calm = _blind_table(stays, blind=1.0)
    assert calm["g1h1"]["b"] < 0.02                                         # an opponent that does not come threatens nothing
    _, half = _blind_table(comes, blind=0.5)
    assert half["g1h1"]["q"] == pytest.approx(plain["g1h1"]["q"] - 0.5 * half["g1h1"]["b"], abs=1e-3)


def test_a_reply_everyone_expects_is_less_of_a_surprise() -> None:
    comes = _certain_of("f8g7", mover_white=False)
    anything = _certain_of("f8g7", mover_white=False, liking=0.0)           # every reply as likely as another
    _, full = _blind_table(anything, blind=1.0)
    _, usual = _blind_table(anything, blind=1.0, blind_surprise=2.0)
    assert 0.01 < usual["g1h1"]["b"] < full["g1h1"]["b"]                    # one unseen reply among many: nearly all of it
    assert usual["g1h1"]["b"] > 0.6 * full["g1h1"]["b"]
    _, expected = _blind_table(comes, blind=1.0, blind_surprise=2.0)
    assert expected["g1h1"]["b"] < 0.02                                     # the one reply I would guess: next to nothing


def test_a_reply_i_would_see_is_no_surprise() -> None:
    # the same position with a white pawn on h6, which could take on g7: the bishop's arrival is in view
    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset(["5bk1/5p1p/6pP/8/3R4/8/6PP/6K1 w - - 0 1"])
    settings = {"max_depth": 3, "trust": 0.0, "unaware": 0.0, "prior_bonus": 0.0, "blind_moves": 64, "blind": 1.0,
                "blind_surprise": 0.0}
    for name, value in settings.items():
        engine.set_option(name, value)
    engine.set_opponent_net(_certain_of("f8g7", mover_white=False))
    engine.choose(100.0, 30.0)
    table = {entry["m"]: entry for entry in engine.last_decision()["top"]}
    assert table["g1h1"]["b"] < 0.02


def test_the_look_at_the_replies_keeps_to_its_share_of_the_time() -> None:
    import time

    engine = pywrap.SearchEngine(chess.WHITE, seed=1, max_particles=100, threads=1)
    engine.reset([TRAPPED_ROOK])
    engine.set_opponent_net(_certain_of("a8b8", mover_white=False))
    for name, value in (("expect", 0.3), ("expect_depth", 4), ("expect_particles", 100000), ("expect_replies", 64)):
        engine.set_option(name, value)
        assert engine.get_option(name) == value
    started = time.perf_counter()
    uci, _ = engine.choose(100.0, 0.4)
    assert time.perf_counter() - started < 0.8 and chess.Move.from_uci(uci) in FowBoard(TRAPPED_ROOK).pseudo_legal_moves


@pytest.mark.parametrize("seed", range(4))
def test_the_rows_say_which_pieces_the_mover_remembers(seed: int) -> None:
    moves = random_game(seed, 80)
    data = pywrap.game_tokens(moves, memory=True)
    plain = pywrap.game_tokens(moves)
    for key in ("tokens", "legal", "flags", "counts", "played", "quiet", "history"):  # nothing else changes
        assert np.array_equal(data[key], plain[key])
    board = FowBoard()
    # by colour: where it has seen a piece of the other side since that piece last moved, or lost a piece to it
    known: dict[bool, set[int]] = {chess.WHITE: set(), chess.BLACK: set()}
    told = 0
    for row, uci in enumerate(moves):
        mover = board.turn
        flip = 0 if mover else 56
        wanted = {(square ^ flip) * 6 + board.piece_at(square).piece_type - 1 for square in known[mover]}
        assert {int(t) for t in data["memory"][row] if t >= 0} == wanted, (seed, row)
        told += len(wanted)
        for side in (chess.WHITE, chess.BLACK):
            view = observation(board, side)
            known[side] |= {sq for sq, piece in board.piece_map().items() if piece.color != side and view[sq] != "?"}
        move = chess.Move.from_uci(uci)
        takes = board.piece_at(move.to_square) is not None or (
            board.piece_at(move.from_square).piece_type == chess.PAWN
            and chess.square_file(move.from_square) != chess.square_file(move.to_square))
        board.push(move)
        known[not mover].discard(move.from_square)
        if takes:
            known[not mover].add(move.to_square)   # the side that lost a piece knows something stands there
        else:
            known[not mover].discard(move.to_square)
        for side in (chess.WHITE, chess.BLACK):
            known[side] = {sq for sq in known[side] if board.piece_at(sq) is not None and board.piece_at(sq).color != side}
    assert told > 0


def test_a_move_that_newly_attacks_a_remembered_piece_is_marked() -> None:
    # From a ladder game of ours: White lost its bishop on d6 to the queen and no longer sees d6; its knight
    # goes to h4 (at a bishop it has never seen) and then to b5 (at the queen it remembers).
    moves = "d2d4 d7d5 c1f4 c7c5 g1f3 b8c6 c2c3 c5d4 c3d4 c8f5 b1c3 e7e6 e2e3 f8d6 f4d6 d8d6 f3h4 g8f6 c3b5".split()
    data = pywrap.game_tokens(moves, memory=True)
    remembered = {int(t) for t in data["memory"][18] if t >= 0}
    assert {chess.D6 * 6 + chess.QUEEN - 1, chess.F5 * 6 + chess.BISHOP - 1} <= remembered
    assert chess.D6 * 6 + chess.QUEEN - 1 in {int(t) for t in data["memory"][16] if t >= 0}
    to_b5 = int(data["flags"][18][data["played"][18]])
    to_h4 = int(data["flags"][16][data["played"][16]])
    assert to_b5 & 8                        # aims at a piece it remembers
    assert to_h4 & 16 and not to_h4 & 8     # aims at one it does not know of


def test_a_memory_file_survives_the_round_trip_and_a_wrong_one_is_refused(tmp_path) -> None:
    table = np.random.default_rng(0).normal(size=(pywrap.OPP_MEMORY_TOKENS, 8)).astype(np.float32)
    path = tmp_path / "memory.bin"
    pywrap.write_opponent_memory(path, table)
    assert np.array_equal(pywrap.read_opponent_memory(path), table)
    path.write_bytes(path.read_bytes()[:-4])
    with pytest.raises(pywrap.SearchError):
        pywrap.read_opponent_memory(path)
    with pytest.raises(pywrap.SearchError):
        pywrap.write_opponent_memory(path, table[:-1])


def test_remembered_pieces_are_mirrored_with_the_position_and_change_the_scores() -> None:
    import torch

    from sprint.train.train_opp import MEMORY, TOKENS, OppModel, batch_scores

    torch.manual_seed(0)
    model = OppModel(16, 16, history=False, memory=True)
    with torch.no_grad():
        model.memory.weight[:MEMORY].normal_(std=0.5)
    board = FowBoard("4k3/8/8/8/8/8/3P4/1N2K3 w - - 0 1")          # nobody can castle
    mirrored = FowBoard("3k4/8/8/8/8/8/4P3/3K2N1 w - - 0 1")       # the same with the files reversed
    tokens = sorted(expected_tokens(board))
    legal = [m.from_square * 64 + m.to_square for m in sorted(fow_moves(board), key=lambda m: m.uci())]
    data = {
        "tokens": torch.tensor([tokens + [-1] * (36 - len(tokens))], dtype=torch.int16),
        "history": torch.full((1, 4), -1, dtype=torch.int16),
        "legal": torch.tensor([legal + [0xFFFF] * (128 - len(legal))], dtype=torch.int32),
        "team": torch.zeros(1, dtype=torch.long),
        "memory": torch.tensor([[chess.E8 * 6 + chess.KING - 1] + [-1] * 15], dtype=torch.int16),   # White remembers the king on e8
    }
    twin_tokens = sorted(expected_tokens(mirrored))
    twin = torch.tensor([twin_tokens + [TOKENS] * (36 - len(twin_tokens))])
    with torch.no_grad():
        flipped, _ = batch_scores(model, data, torch.tensor([0]), mirror=1.0)
        told, _ = batch_scores(model, data, torch.tensor([0]))
        direct = model(twin, None, None, torch.tensor([[chess.D8 * 6 + chess.KING - 1] + [MEMORY] * 15]))[0]
        untold = model(torch.where(data["tokens"].long() < 0, TOKENS, data["tokens"].long()), None)[0]
    for k, cls in enumerate(legal):
        assert float(flipped[0, k]) == pytest.approx(float(direct[((cls >> 6) ^ 7) * 64 + ((cls & 63) ^ 7)]), abs=1e-5)
    assert not np.allclose(told[0, :len(legal)].numpy(), untold[legal].numpy(), atol=1e-3)   # being told changes the scores
