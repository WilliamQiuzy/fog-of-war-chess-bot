"""Every piece (not pawn) our side A lost in a match: what took it, whether we saw the taker, whether it was guarded."""
import json, os, sys
WHO = os.environ.get("WHO", "A")
from collections import Counter
from pathlib import Path
import chess

def board_of(text: str, white_to_move: bool) -> chess.Board:
    board = chess.Board(None)
    for square, char in enumerate(text):
        if char not in "-?":
            board.set_piece_at(square, chess.Piece.from_symbol(char))
    board.turn = white_to_move
    return board

for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    table = Counter(); moves = 0; exchanges = Counter()
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        white = game["white"] == WHO
        side = "white" if white else "black"
        frames = game["frames"]
        for t in range(1, len(frames)):
            mover_white = (t - 1) % 2 == 0
            if mover_white == white:
                moves += 1
                continue
            move = chess.Move.from_uci(frames[t]["move"])
            before = frames[t - 1]["board"]
            victim, taker = before[move.to_square], before[move.from_square]
            if victim in "-?" or victim.lower() in "pk" or victim.isupper() != white:
                continue
            view_then = frames[t - 1][side]           # what we saw after our own move
            view_earlier = frames[t - 2][side] if t >= 2 else view_then  # and before it
            seen = "seen before our move" if view_earlier[move.from_square] != "?" else "seen only after our move" if view_then[move.from_square] != "?" else "never seen"
            ours = chess.Move.from_uci(frames[t - 1]["move"]) if t >= 2 else None
            how = "moved there" if ours is not None and ours.to_square == move.to_square else "stood there"
            guarded = bool(board_of(before, not white).attackers(white, move.to_square))
            table[(victim.lower(), taker.lower(), seen, how)] += 1
            exchanges[(victim.lower(), seen, "guarded" if guarded else "unguarded")] += 1
    total = sum(table.values())
    print(f"{name}: {total} pieces lost in {moves} own moves ({1000 * total / moves:.1f} per 1000)")
    for piece in "qrbn":
        rows = {k: v for k, v in table.items() if k[0] == piece}
        n = sum(rows.values())
        by_taker = Counter(); by_seen = Counter(); by_how = Counter()
        for (_, taker, seen, how), v in rows.items():
            by_taker[taker] += v; by_seen[seen] += v; by_how[how] += v
        guard = {k[1] + "/" + k[2]: v for k, v in exchanges.items() if k[0] == piece}
        print(f"  {piece}: {n:4d} | taken by {dict(by_taker.most_common())} | {dict(by_seen.most_common())} | {dict(by_how)}")
        print(f"       guarded or not: {dict(sorted(guard.items(), key=lambda kv: -kv[1]))}")
