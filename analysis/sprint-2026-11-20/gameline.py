"""One ladder game as a line of moves with the material balance from our side, from a ply on."""
import json, sys
from pathlib import Path
import chess
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
game = json.loads((Path.home() / "fow-sprint/data/ladder/games" / f"{sys.argv[1]}.json").read_text())
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
white = game["white"] == "Preface"
frames = game["frames"]
board = chess.Board()
out = []
for t, f in enumerate(frames[1:], start=1):
    move = chess.Move.from_uci(f["move"])
    piece = board.piece_at(move.from_square)
    victim = board.piece_at(move.to_square)
    text = f"{piece.symbol().upper() if piece else '?'}{chess.square_name(move.from_square)}{'x' + victim.symbol() if victim else '-'}{chess.square_name(move.to_square)}"
    board.push(move)
    bal = sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in f["board"] if c.isalpha())
    ours = (t % 2 == 1) == white
    if t >= start:
        out.append(f"{t}{'*' if ours else ' '}{text}({bal:+d})")
print(sys.argv[1], "we are", "white" if white else "black", "| * = our move |", game["result"], game.get("reason"))
for i in range(0, len(out), 8):
    print("  " + "  ".join(out[i:i + 8]))
print(board.fen())
