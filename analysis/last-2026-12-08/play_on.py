"""play_on.py: white_why.py's player, then the game goes on: our bot against Stockfish on the true board.

    PYTHONPATH=PACKAGE python play_on.py COLOUR SCALE SEED MORE MOVE...   (env PACKAGE, ENGINE, CLOCK as white_why.py)

After the scripted MOVE... (ours forced, as there) the bot plays MORE moves of its own; the other side is
Stockfish (20000 nodes) seeing everything.  Prints our log lines from the last scripted turn on and the
engine's value of the true position for us after each of our moves.  A check that the bot carries on soundly
after a prepared position (v15), not a measure of strength.  Scratch (2026-12-08).

Below, white_why.py's own text:
What the search thinks at our move after a scripted line, for either colour, and what the belief holds.  Scratch.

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
scale, seed, more, line = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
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
import chess.engine  # noqa: E402
judge = chess.engine.SimpleEngine.popen_uci(ENGINE)
judge.configure({"Threads": 1})
player.observe(referee.observation(board, colour))
script = list(line)
played = 0
while played < more and board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None:
    if board.turn == colour:
        reply = player.choose(float(os.environ.get("CLOCK", "120")))
        if script:
            move = chess.Move.from_uci(script.pop(0))
        else:
            move, played = reply, played + 1
            print("ours:", LOG.getvalue().strip().splitlines()[-1][:420])
        player.record(move)
    elif script:
        move = chess.Move.from_uci(script.pop(0))
    else:
        standard = chess.Board(board.fen())
        if standard.is_valid() and not standard.is_game_over():
            move = judge.play(standard, chess.engine.Limit(nodes=20000)).move
        else:  # a king left to be taken: take it if it can be, else anything
            takes = [m for m in board.pseudo_legal_moves if board.piece_type_at(m.to_square) == chess.KING]
            move = takes[0] if takes else next(iter(board.pseudo_legal_moves))
    board.push(move)
    player.observe(referee.observation(board, colour))
    if board.turn != colour and not script and played:
        standard = chess.Board(board.fen())
        value = judge.analyse(standard, chess.engine.Limit(nodes=200000))["score"].pov(colour).score(mate_score=10000) / 100 if standard.is_valid() and not standard.is_game_over() else float("nan")
        print(f"   after {move.uci()}: true value for us {value:+.2f}; particles {player.engine.particle_count() if player.engine else None}")
problems = [text for text in LOG.getvalue().splitlines() if "problem" in text]
print("problem lines:", len(problems), problems[:5])
print("kings:", board.king(chess.WHITE) is not None, board.king(chess.BLACK) is not None, "fallbacks", player.fallbacks)
sys.stdout.flush()
judge.quit()
player.close()
os._exit(0)
