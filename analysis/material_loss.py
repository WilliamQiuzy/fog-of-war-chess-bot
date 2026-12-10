"""Where do our games get lost?  Material events from our side in arena-format replays.

    python material_loss.py <team id or 'A'/'B' for local replays> <replay.json> [more ...]

For every capture of one of our pieces: could we see the capturing piece before our previous move
(we left it there or moved into it), or did it come out of the fog?  Also the material balance at
plies 20/40/60 and when the game was first down three points for good.
"""
import json
import sys
from collections import Counter

import chess

from sprint.starter_rules import FowBoard, observation

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def balance(board: chess.Board, side: chess.Color) -> int:
    return sum(VALUE[p.piece_type] * (1 if p.color == side else -1) for p in board.piece_map().values())


def analyse(replay: dict, ours_white: bool) -> dict:
    side = chess.WHITE if ours_white else chess.BLACK
    board = FowBoard()
    frames = replay["frames"]
    events, curve = [], [0]
    view_before_our_move = observation(board, side)
    for ply, frame in enumerate(frames[1:]):
        move = chess.Move.from_uci(frame["move"])
        if board.turn == side:
            view_before_our_move = observation(board, side)
        elif board.is_capture(move):
            victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
            attacker = board.piece_type_at(move.from_square)
            seen = view_before_our_move[move.from_square] != "?" and \
                view_before_our_move[move.from_square].lower() == chess.piece_symbol(attacker)
            # was our piece defended (do we recapture next)?  recorded as the swing two plies later
            events.append({"ply": ply, "victim": victim, "attacker": attacker, "attacker_seen": seen})
        board.push(move)
        curve.append(balance(board, side))
    result = replay["result"]
    points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == ours_white)
    down_for_good = next((ply for ply in range(len(curve)) if all(v <= -3 for v in curve[ply:])), None)
    return {"points": points, "plies": len(frames) - 1, "curve": curve, "events": events, "down_for_good": down_for_good}


def main() -> None:
    who, paths = sys.argv[1], sys.argv[2:]
    rows = []
    for path in paths:
        replay = json.load(open(path))
        if who in ("A", "B"):
            ours_white = replay["white"] == who
        else:
            ours_white = replay.get("whitePlayerId") == who
        rows.append(analyse(replay, ours_white))
    for label, group in (("wins", [r for r in rows if r["points"] == 1.0]), ("losses", [r for r in rows if r["points"] == 0.0])):
        if not group:
            continue
        n = len(group)
        def at(ply):
            return sum(r["curve"][min(ply, len(r["curve"]) - 1)] for r in group) / n
        lost_value = Counter()
        lost_count = Counter()
        for r in group:
            for e in r["events"]:
                key = "attacker seen before our move" if e["attacker_seen"] else "attacker came out of the fog"
                lost_value[key] += VALUE[e["victim"]]
                lost_count[key] += 1
        down = [r["down_for_good"] for r in group if r["down_for_good"] is not None]
        print(f"{label}: {n} games, mean plies {sum(r['plies'] for r in group) / n:.0f}; material balance at ply 20/40/60/end: "
              f"{at(20):+.1f} {at(40):+.1f} {at(60):+.1f} {sum(r['curve'][-1] for r in group) / n:+.1f}")
        for key in lost_value:
            print(f"   our pieces captured, {key}: {lost_count[key] / n:.1f} per game, {lost_value[key] / n:.1f} points per game")
        if label == "losses":
            print(f"   down three points for good in {len(down)} of {n} losses, from ply {sorted(down)[len(down) // 2] if down else '-'} (median); "
                  f"final balance <= -3 in {sum(r['curve'][-1] <= -3 for r in group)} of {n}")


if __name__ == "__main__":
    main()
