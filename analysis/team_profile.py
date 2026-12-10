"""How does a team play?  Material, captures, checks and piece protection from its side.

    python team_profile.py archive <replays dir> <team id> [games]     # newest games of a ladder team
    python team_profile.py files <A|B|team id> <replay.json> [...]     # local or ladder replays

Everything is computed from the true boards, which a replay contains; nothing here is available in play.
"""
import glob
import gzip
import json
import sys

import chess

from sprint.starter_rules import FowBoard, observation

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
KEYS = ("games", "plies", "bal20", "bal40", "bal60", "took", "took_free", "lost", "lost_free", "lost_fog",
        "checks_given", "checks_given_hidden", "own_moves", "protected", "protected_n", "king_moves_early", "castled")


def balance(board, side):
    return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())


def profile(moves, ours_white):
    side = chess.WHITE if ours_white else chess.BLACK
    board = FowBoard()
    row = dict.fromkeys(KEYS, 0.0)
    row["games"], row["plies"] = 1, len(moves)
    seen_before = observation(board, side)
    curve = [0]
    pending = None  # (square, value, ours) of the capture just made, to see whether it is answered on the same square
    for ply, uci in enumerate(moves):
        move = chess.Move.from_uci(uci)
        mine = board.turn == side
        if mine:
            seen_before = observation(board, side)
        capture = board.is_capture(move)
        answered = pending is not None and capture and move.to_square == pending[0]
        if pending is not None and not answered:
            row["took_free" if pending[2] else "lost_free"] += pending[1]
        pending = None
        if capture:
            victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
            row["took" if mine else "lost"] += VALUE[victim]
            if not mine and seen_before[move.from_square] == "?":
                row["lost_fog"] += VALUE[victim]
            pending = (move.to_square, VALUE[victim], mine)
        if mine:
            row["own_moves"] += 1
            if board.piece_type_at(move.from_square) == chess.KING and ply < 40:
                row["castled" if board.is_castling(move) else "king_moves_early"] += 1
        board.push(move)
        curve.append(balance(board, side))
        if mine:
            their_king = board.king(not side)
            if their_king is not None and board.is_attacked_by(side, their_king):
                row["checks_given"] += 1
                theirs = observation(board, not side)
                if all(theirs[sq] == "?" for sq in board.attackers(side, their_king)):
                    row["checks_given_hidden"] += 1
            if 16 <= ply < 60:  # after our move: which of our pieces (not pawns, not the king) have a defender?
                for square, piece in board.piece_map().items():
                    if piece.color == side and piece.piece_type not in (chess.PAWN, chess.KING):
                        row["protected_n"] += 1
                        row["protected"] += bool(board.attackers(side, square))
    for ply in (20, 40, 60):
        row[f"bal{ply}"] = curve[min(ply, len(curve) - 1)]
    return row


def report(label, rows):
    if not rows:
        return
    total = {key: sum(row[key] for row in rows) for key in KEYS}
    n, moves = total["games"], max(total["own_moves"], 1)
    print(f"{label:28s} n={n:4.0f} plies {total['plies'] / n:5.1f} | balance@20/40/60 {total['bal20'] / n:+5.2f} {total['bal40'] / n:+5.2f} "
          f"{total['bal60'] / n:+5.2f} | took {total['took'] / n:5.1f} (free {total['took_free'] / n:4.1f}) lost {total['lost'] / n:5.1f} "
          f"(free {total['lost_free'] / n:4.1f}, from fog {total['lost_fog'] / n:4.1f}) | checks/100 moves {100 * total['checks_given'] / moves:4.1f} "
          f"(hidden {100 * total['checks_given_hidden'] / moves:4.1f}) | pieces protected {total['protected'] / max(total['protected_n'], 1):.3f} "
          f"| castled {total['castled'] / n:.2f} early king moves {total['king_moves_early'] / n:.2f}")


def main():
    mode = sys.argv[1]
    games = []  # (moves, ours_white, points)
    if mode == "archive":
        folder, team, limit = sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 400
        for path in sorted(glob.glob(folder + "/compact-*.jsonl.gz")):
            with gzip.open(path, "rt") as lines:
                for line in lines:
                    record = json.loads(line)
                    if team in (record.get("whitePlayerId"), record.get("blackPlayerId")) and record.get("moves"):
                        white = record["whitePlayerId"] == team
                        result = record["result"]
                        points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == white)
                        games.append((record["moves"], white, points))
            if len(games) >= limit:
                break
        games = games[:limit]
        label = sys.argv[5] if len(sys.argv) > 5 else team[:12]
    else:
        who, label = sys.argv[2], sys.argv[2][:12]
        for path in sys.argv[3:]:
            replay = json.load(open(path))
            white = replay["white"] == who if who in ("A", "B") else replay.get("whitePlayerId") == who
            result = replay["result"]
            if result not in ("1-0", "0-1", "1/2-1/2"):
                continue
            points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == white)
            games.append(([frame["move"] for frame in replay["frames"][1:]], white, points))
    rows = [(profile(moves, white), points) for moves, white, points in games]
    score = sum(points for _, points in rows) / max(len(rows), 1)
    print(f"== {label}: {len(rows)} games, score {score:.3f}")
    report("  all", [row for row, _ in rows])
    report("  wins", [row for row, points in rows if points == 1.0])
    report("  losses", [row for row, points in rows if points == 0.0])


if __name__ == "__main__":
    main()
