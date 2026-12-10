"""What the search thinks at our move after a scripted line, for either colour, and what the belief holds.  Scratch.

    PYTHONPATH=~/fow-sprint/repo python white_why.py COLOUR SCALE SEED SHOW MOVE...

MOVE... is the whole game so far (both sides) in UCI; our own moves are forced (the search still runs at each,
so the player's state is the game's), the table is printed at the first position where it is our turn and no
move is left.  SHOW names moves to list besides the four best.  Live settings without the engine adviser.
Also printed: the share of the belief's weight in which the target square of each SHOW move is attacked by the
other side (on that particle's full board).
"""
import io
import os
import sys
from pathlib import Path

import chess

from sprint.bot.hybrid_bot import HybridPlayer, load_net
from sprint.bot.search_bot import load_eval_weights, load_opponent_net
try:
    from sprint.search.testkit import referee
except ImportError:  # an unpacked submission has no test kit: the same names come from the starter rules
    import sprint.starter_rules as referee

sys.path.insert(0, str(Path.home() / "fow-sprint/runs/analysis/train-2026-12-04"))
from setup_smoke import OPTIONS, RUNS  # noqa: E402


def full_board(key: str) -> chess.Board:
    """A particle's board: its key is 64 squares from a1 to h8 ("-" empty), then turn, castling, en passant."""
    board = chess.Board(None)
    for square, symbol in enumerate(key.split("/")[0]):
        if symbol != "-":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


colour = chess.WHITE if sys.argv[1].lower().startswith("w") else chess.BLACK
scale, seed, show, line = float(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5:]
PACKAGE = os.environ.get("PACKAGE")  # an unpacked submission: its own model, weights and opponent net (run with PYTHONPATH on it)
model = load_net(Path(PACKAGE) / "model.pt" if PACKAGE else RUNS / "box-v3-risk-128x10" / "ckpt-best.pt")
weights = load_eval_weights(Path(PACKAGE) / "eval.json" if PACKAGE else RUNS / "eval-v4" / "eval.json", "smoke")
opponent = load_opponent_net(Path(PACKAGE) / "opp.bin" if PACKAGE else RUNS / "opp-a" / "opp.bin", "smoke")
ENGINE = os.environ.get("ENGINE")  # a Stockfish binary: the live adviser with its live settings
ALL_OPTIONS = dict(OPTIONS) | ({"engine_aversion": 3.0, "engine_nodes": 5000.0, "engine_share": 0.15, "engine_veto": 0.03} if ENGINE else {})
LOG = io.StringIO()
player = HybridPlayer(colour, model, seed=seed, budget_scale=scale, options=ALL_OPTIONS, log=LOG,
                      guidance={"weight_strength": 0.0}, variety=6, eval_weights=weights, opponent_net=opponent,
                      repertoire="triangle", engine_path=ENGINE,
                      **({"threads": int(os.environ["THREADS"])} if os.environ.get("THREADS") else {}))  # search threads
board = referee.FowBoard()
player.observe(referee.observation(board, colour))
for uci in [*line, None]:
    if board.turn == colour:
        reply = player.choose(float(os.environ.get("CLOCK", "120")))
        if uci is None:
            top = player.engine.last_decision()["top"]
            best = max(player._score(entry) for entry in top)
            shown = sorted(top, key=lambda entry: -player._score(entry))[:4] + [entry for entry in top if entry["m"] in show]
            print(f"sent {reply.uci()} | " + " | ".join(
                f"{entry['m']} below best {best - player._score(entry):.2f} l={entry['l']:.3f} f={entry.get('f', 1)}" for entry in shown))
            particles = list(player.engine.particles())
            total = sum(weight for _, weight in particles)
            print(f"{len(particles)} particles; advice {player.advice}; varied or set-up: {player.setup_move}")
            for text in LOG.getvalue().strip().splitlines()[:-1] if os.environ.get("ALL") else []:  # the moves before
                print("earlier:", text[:600])
            print("log:", LOG.getvalue().strip().splitlines()[-1][:600])
            for move in show:
                square = chess.parse_square(move[2:4])
                hit = sum(weight for key, weight in particles if full_board(key).is_attacked_by(not colour, square))
                print(f"  {move}: {chess.square_name(square)} attacked by the other side in {hit / total:.1%} of the belief")
            if ENGINE and os.environ.get("DETAIL"):  # the adviser's value of each SHOW move, particle by particle
                for key, weight in sorted(particles, key=lambda particle: -particle[1]):
                    answer = player.adviser.advise([(key, weight)], show, seconds=2.0, max_particles=1, nodes=5000)
                    hidden = " ".join(f"{chess.square_name(square)}={piece.symbol()}" for square, piece in sorted(full_board(key).piece_map().items())
                                      if piece.color != colour and chess.square_rank(square) in ((2, 3, 4, 5) if colour else (2, 3, 4, 5)))
                    values = " ".join(f"{move} {value:.2f}" for move, value in (answer or {}).get("values", {}).items())
                    print(f"  weight {weight / total:.3f} | {values} | theirs off the back ranks: {hidden}")
            sys.stdout.flush()
            player.close()
            os._exit(0)  # the engine library's thread would keep the process alive
        move = chess.Move.from_uci(uci)
        player.record(move)
    else:
        if uci is None:
            break
        move = chess.Move.from_uci(uci)
    board.push(move)
    player.observe(referee.observation(board, colour))
