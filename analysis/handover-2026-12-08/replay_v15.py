"""Play a recorded game again with an unpacked package's player on one side; the other side's moves are the record's.

    cd PACKAGE && FOW_SEARCH_NO_BUILD=1 FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s6/libfowsearch.dylib PYTHONPATH=. \
        python replay_v15.py GAMES.pkl GAME_ID COLOUR [UNTIL_PLY] [SEED]

At each of our turns the player chooses; its move is printed with the record's, and the record's is the one
played on (so the player's state stays the game's).  Stops after UNTIL_PLY's decision or at the end of the
record.  The live settings with the engine adviser (ENGINE, default the Homebrew Stockfish).
"""
import io
import json
import os
import pickle
import sys
from pathlib import Path

import chess

from sprint.bot.hybrid_bot import HybridPlayer, load_net
from sprint.bot.search_bot import load_eval_weights, load_opponent_net
import sprint.starter_rules as referee

OPTIONS = {"aversion": 3.0, "belief_particles": 40000.0, "deepen_fraction": 0.15, "late_reduction": 1.0,
           "loss_tolerance": 0.0, "null_reduction": 2.0, "partial_second": 1.0, "prior_bonus": 0.15,
           "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05, "prior_threads": 4.0,
           "risk_rule": 2.0, "risk_strength": 1.0, "time_base": 1.2, "time_cap": 12.0, "time_share": 0.05,
           "tt_megabytes": 64.0, "unaware": 0.3,
           "engine_aversion": 3.0, "engine_nodes": 5000.0, "engine_share": 0.15, "engine_veto": 0.03}

games = pickle.loads(Path(sys.argv[1]).read_bytes())
moves = games[sys.argv[2]]["moves"]
colour = chess.WHITE if sys.argv[3].lower().startswith("w") else chess.BLACK
until = int(sys.argv[4]) if len(sys.argv) > 4 else len(moves) - 1
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
package = Path.cwd()
log = io.StringIO()
player = HybridPlayer(colour, load_net(package / "model.pt"), seed=seed, options=OPTIONS, log=log,
                      guidance={"weight_strength": 0.0}, variety=6,
                      eval_weights=load_eval_weights(package / "eval.json", "replay"),
                      opponent_net=load_opponent_net(package / "opp.bin", "replay"), repertoire="triangle",
                      engine_path=os.environ.get("ENGINE", "/opt/homebrew/bin/stockfish"))
board = referee.FowBoard()
player.observe(referee.observation(board, colour))
clock, same, other, lines = float(os.environ.get("CLOCK", "176")), 0, 0, 0
for ply, uci in enumerate(moves):
    if ply > until:
        break
    if board.turn == colour:
        chosen = player.choose(clock)
        row = json.loads(log.getvalue().strip().splitlines()[-1])
        clock -= row.get("ms", 0) / 1000.0
        same, other, lines = same + (chosen.uci() == uci), other + (chosen.uci() != uci), lines + ("line" in row or "move" in (row.get("prep") or {}))
        tags = " ".join(f"{name}={row[name]}" for name in ("line", "prep", "repeat", "setup", "deferred") if name in row)
        print(f"ply {ply}: chose {chosen.uci()} record {uci} {'' if chosen.uci() == uci else '<-- differs '}"
              f"| search {row.get('move')} value {row.get('value')} ms {row.get('ms')} {tags}", flush=True)
        player.record(chess.Move.from_uci(uci))
    board.push(chess.Move.from_uci(uci))
    player.observe(referee.observation(board, colour))
problems = [text for text in log.getvalue().splitlines() if "problem" in text]
print(f"our moves: {same} as the record, {other} different, {lines} from the lines; clock left {clock:.1f}; problems: {problems}")
sys.stdout.flush()
player.close()
os._exit(0)
