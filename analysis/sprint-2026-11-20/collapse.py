"""In the games our bot (A) lost: where its own value collapsed, and what the opponent had just done."""
import json, os, sys
WHO = os.environ.get("WHO", "A")  # the side looked at
from collections import Counter
from pathlib import Path
import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
LOST, HELD = -0.6, -0.3
q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")

def board_of(text: str, white_to_move: bool) -> chess.Board:
    board = chess.Board(None)
    for square, char in enumerate(text):
        if char not in "-?":
            board.set_piece_at(square, chess.Piece.from_symbol(char))
    board.turn = white_to_move
    return board

def material(text: str, white: bool) -> int:
    own = sum(VALUE[c.lower()] for c in text if c.isalpha() and c.isupper() == white)
    other = sum(VALUE[c.lower()] for c in text if c.isalpha() and c.isupper() != white)
    return own - other

for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    kinds = Counter(); before = []; ahead = []; lead = []; total = 0; never = 0; details = Counter(); mat_at = []
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        white = game["white"] == WHO
        if game["result"] != ("0-1" if white else "1-0"):
            continue
        total += 1
        side = "white" if white else "black"
        rows = [json.loads(l) for l in game["privateDiagnostics"][side].splitlines() if l.startswith("{")]
        frames = game["frames"]
        values = [row.get("value", 0.0) for row in rows]
        k = len(values)
        while k > 0 and values[k - 1] < LOST:
            k -= 1
        if k == len(values):
            never += 1  # the value never said lost: taken by surprise at the end
            k = len(values)  # treat the king capture itself as the collapse
        if k == 0:
            kinds["lost from the first move on"] += 1
            continue
        offset = 0 if white else 1
        t_prev, t_now = 2 * (k - 1) + offset, 2 * k + offset  # plies of our move k-1 and of the position after their reply
        if t_now >= len(frames):
            # the game ended with their reply taking the king: the last frame is after our move
            t_now = len(frames) - 1
        prev_value = values[k - 1]
        before.append(prev_value)
        lead.append(len(values) - k)
        mat_before = material(frames[t_prev]["board"], white)
        mat_after = material(frames[t_now]["board"], white)
        mat_at.append(mat_before)
        our_move = frames[t_prev + 1]["move"] if t_prev + 1 < len(frames) else None
        reply = frames[t_prev + 2]["move"] if t_prev + 2 < len(frames) else None
        view_before = frames[t_prev][side]
        view_after = frames[t_prev + 1][side] if t_prev + 1 < len(frames) else view_before
        if reply is None:
            kinds["king taken at once (value had not seen it)"] += 1
            continue
        move = chess.Move.from_uci(reply)
        victim = frames[t_prev + 1]["board"][move.to_square]
        now = board_of(frames[t_now]["board"], white)
        king = now.king(white)
        attackers = list(now.attackers(not white, king)) if king is not None else []
        view_now = frames[t_now][side]
        if attackers:
            hidden = all(view_now[sq] == "?" for sq in attackers)
            kind = "their reply attacked our king from " + ("where we do not see" if hidden else "where we see")
        elif victim not in "-?" and VALUE[victim.lower()] >= 3:
            seen_before = view_before[move.from_square] != "?"
            seen_after = view_after[move.from_square] != "?"
            moved_there = our_move is not None and chess.Move.from_uci(our_move).to_square == move.to_square
            kind = "their reply took a piece (" + ("attacker seen" if seen_before else "attacker seen only after our move" if seen_after else "attacker never seen") + ")"
            details[("we moved onto the square" if moved_there else "the piece stood there", victim.lower())] += 1
        elif mat_after < mat_before:
            kind = "their reply took a pawn"
        else:
            kind = "quiet reply (nothing taken, king not attacked)"
        kinds[kind] += 1
    print(f"{name}: {total} games lost; value never below {LOST} before the end in {never}")
    print(f"  value one move before the collapse: median {q(before, .5):+.2f}, quartiles {q(before, .25):+.2f} / {q(before, .75):+.2f}; share still >= {HELD}: {sum(v >= HELD for v in before) / max(1, len(before)):.0%}")
    print(f"  own moves played after the collapse: median {q(lead, .5)}, quartiles {q(lead, .25)} / {q(lead, .75)} | material before it (ours - theirs, pawns): median {q(mat_at, .5)}, quartiles {q(mat_at, .25)} / {q(mat_at, .75)}")
    for kind, count in kinds.most_common():
        print(f"  {count:4d} ({count / total:4.0%})  {kind}")
    print("  pieces taken:", dict(details.most_common(8)))
