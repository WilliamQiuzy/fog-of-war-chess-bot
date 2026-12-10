"""What a team's positions look like against strong opponents, next to its opponents' in the same games: at
level material, plies 16-99, on the true board.  For the side to move: hidden winning attacks open to it,
its unguarded pieces and how many of them are attacked, how much of it the other side sees, what it sees,
king shelter, and for the move it then plays where the piece lands.
    PYTHONPATH=. python shape.py TEAM.jsonl MIN_VERSION MIN_OPPONENT_RATING [MAX_GAMES]
    PYTHONPATH=. python shape.py ladder VERSION MIN_OPPONENT_RATING            (our own ladder games)
One-off analysis script, not repository code.
"""
import collections, json, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def hidden_attacks(board, white, fow_moves, observation):
    kinds = set()
    for move in fow_moves(board):
        mover = board.piece_at(move.from_square)
        if mover is None or board.piece_at(move.to_square) is not None:
            continue
        after = board.copy()
        after.push(move)
        if after.king(not white) is None or after.piece_at(move.to_square) is None:
            continue
        if observation(after, not white)[move.to_square] != "?":
            continue
        for target in after.attacks(move.to_square):
            piece = after.piece_at(target)
            if piece is None or piece.color == white or piece.piece_type not in WORTH:
                continue
            if target in board.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                continue
            if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target):
                kinds.add("long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short")
                break
    return kinds


def one(game):
    from sprint.starter_rules import FowBoard, fow_moves, observation
    team_white = game["side"] == "white"
    c = collections.Counter()
    truth = FowBoard()
    moves = [chess.Move.from_uci(m) for m in game["moves"]]
    for t, move in enumerate(moves):
        white = t % 2 == 0
        who = "team" if white == team_white else "opp"
        balance = sum(VALUE[p.piece_type] * (1 if p.color else -1) for p in truth.piece_map().values())
        if 16 <= t < 100 and abs(balance) <= 1 and truth.king(True) is not None and truth.king(False) is not None:
            c[(who, "n")] += 1
            for kind in hidden_attacks(truth, white, fow_moves, observation):
                c[(who, "open " + kind)] += 1
            mine = [(sq, p) for sq, p in truth.piece_map().items() if p.color == white]
            view_other = observation(truth, not white)
            view_mine = observation(truth, white)
            pieces = [(sq, p) for sq, p in mine if p.piece_type in WORTH]
            loose = [sq for sq, p in pieces if not truth.is_attacked_by(white, sq)]
            c[(who, "pieces")] += len(pieces)
            c[(who, "loose")] += len(loose)
            c[(who, "loose attacked")] += sum(truth.is_attacked_by(not white, sq) for sq in loose)
            c[(who, "pieces seen by other")] += sum(view_other[sq] != "?" for sq, _ in pieces)
            c[(who, "squares seen")] += sum(ch != "?" for ch in view_mine)
            theirs = [sq for sq, p in truth.piece_map().items() if p.color != white and p.piece_type in WORTH]
            c[(who, "their pieces")] += len(theirs)
            c[(who, "their pieces seen")] += sum(view_mine[sq] != "?" for sq in theirs)
            queen = [sq for sq, p in mine if p.piece_type == chess.QUEEN]
            c[(who, "has queen")] += bool(queen)
            c[(who, "queen far")] += sum((chess.square_rank(sq) >= 4) == white for sq in queen)
            king = truth.king(white)
            rank, file = chess.square_rank(king), chess.square_file(king)
            c[(who, "king home rank")] += rank == (0 if white else 7)
            c[(who, "king wing")] += file <= 2 or file >= 6
            shelter = 0
            for df in (-1, 0, 1):
                f = file + df
                r = rank + (1 if white else -1)
                if 0 <= f < 8 and 0 <= r < 8:
                    p = truth.piece_at(chess.square(f, r))
                    shelter += p is not None and p.color == white and p.piece_type == chess.PAWN
            c[(who, "shelter pawns")] += shelter
            c[(who, "king seen by other")] += view_other[king] != "?"
            # the move it then plays
            mover = truth.piece_at(move.from_square)
            if mover is not None and mover.piece_type in WORTH:
                after = truth.copy(); after.push(move)
                c[(who, "piece moves")] += 1
                c[(who, "lands guarded")] += after.is_attacked_by(white, move.to_square)
                c[(who, "lands attacked")] += after.is_attacked_by(not white, move.to_square)
                c[(who, "lands unseen by other")] += observation(after, not white)[move.to_square] == "?"
                c[(who, "captures")] += truth.piece_at(move.to_square) is not None
            c[(who, "pawn moves")] += mover is not None and mover.piece_type == chess.PAWN
            c[(who, "king moves")] += mover is not None and mover.piece_type == chess.KING
        truth.push(move)
    return c


if __name__ == "__main__":
    floor = float(sys.argv[3])
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    games = []
    if sys.argv[1] == "ladder":
        for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
            g = json.loads(path.read_text())
            side = "white" if g["white"] == "Preface" else "black"
            other = g["black"] if side == "white" else g["white"]
            if g[side + "Version"] == int(sys.argv[2]) and rating.get(other, 0.0) >= floor:
                games.append({"side": side, "moves": [f["move"] for f in g["frames"][1:]], "white": g["white"], "black": g["black"]})
    else:
        for line in open(sys.argv[1]):
            g = json.loads(line)
            other = g["black"] if g["side"] == "white" else g["white"]
            if g[g["side"] + "Version"] >= int(sys.argv[2]) and g["tc"] == [180.0, 2.0] and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
                games.append(g)
        random.Random(7).shuffle(games)
        games = games[:int(sys.argv[4]) if len(sys.argv) > 4 else 100000]
    with Pool(3) as pool:
        total = collections.Counter()
        for c in pool.imap_unordered(one, games, chunksize=8):
            total.update(c)
    team = games[0][games[0]["side"]]
    print(f"== {team}: {len(games)} games against teams rated {floor:.0f}+; level positions to move: team {total[('team', 'n')]}, opponents {total[('opp', 'n')]}")
    def line(label, key, per, scale=100.0, unit="%"):
        t = scale * total[("team", key)] / max(1, total[("team", per)])
        o = scale * total[("opp", key)] / max(1, total[("opp", per)])
        print(f"   {label:46s} team {t:6.1f}{unit}   opponents {o:6.1f}{unit}")
    line("hidden winning attack open to it, short", "open short", "n")
    line("hidden winning attack open to it, long", "open long", "n")
    line("its pieces unguarded", "loose", "pieces")
    line("unguarded and attacked, per 100 positions", "loose attacked", "n", 100.0, "")
    line("its pieces in the other side's view", "pieces seen by other", "pieces")
    line("the other side's pieces in its view", "their pieces seen", "their pieces")
    line("squares it sees", "squares seen", "n", 1.0, "")
    line("its king in the other side's view", "king seen by other", "n")
    line("has a queen", "has queen", "n")
    line("queen in the far half (of positions with one)", "queen far", "has queen")
    line("king on its home rank", "king home rank", "n")
    line("king on a wing (a-c or g-h file)", "king wing", "n")
    line("pawns right in front of the king", "shelter pawns", "n", 1.0, "")
    line("moves a piece (not pawn or king)", "piece moves", "n")
    line("moves a pawn", "pawn moves", "n")
    line("moves the king", "king moves", "n")
    line("piece move lands on a guarded square", "lands guarded", "piece moves")
    line("piece move lands on an attacked square", "lands attacked", "piece moves")
    line("piece move lands out of the other's view", "lands unseen by other", "piece moves")
    line("piece move is a capture", "captures", "piece moves")
