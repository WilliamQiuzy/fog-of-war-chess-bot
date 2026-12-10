"""Are the men an opponent knows about the ones it attacks and takes?  Knowledge tracked as in secrecy.py.  For
every move at level material in games between teams rated 1850+: each knight, bishop, rook or queen of the
side NOT moving is either known to the mover or secret.  Per 1000 such piece-turns: how often the move newly
attacks it so as to win it (cheaper attacker, or nothing guards it), and how often the move captures it.
    PYTHONPATH=. python target.py [GAMES_PER_PAIRING] [own]
One-off analysis code, not repository code."""
import random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import chess

from load import load, ratings

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def winning(board, sq, colour):
    """Does `colour` attack the piece on sq so as to win it?"""
    x = board.piece_at(sq)
    attackers = board.attackers(colour, sq)
    if not attackers:
        return False
    if not board.attackers(x.color, sq):
        return True
    return min(WORTH[board.piece_at(a).piece_type] or 99 for a in attackers) < WORTH[x.piece_type]


def scan(game):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    known = {sq: True for sq in board.piece_map()}
    out = Counter()
    for t, uci in enumerate(game["moves"]):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        if board.king(True) is None or board.king(False) is None:
            break
        lead = sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
        level = abs(lead) <= 2
        who = game.get("label_white" if white else "label_black", "all")
        before = {}
        if level:
            for sq, p in board.piece_map().items():
                if p.color != white and p.piece_type in PIECES:
                    before[sq] = ("known" if known.get(sq, False) else "secret", winning(board, sq, white), chess.piece_name(p.piece_type))
        capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
        castling = board.is_castling(move)
        board.push(move)
        if board.king(True) is None or board.king(False) is None:
            break
        for sq, (status, was, name) in before.items():
            for key in ((who, status), (who, status, name)):
                out[key + ("turns",)] += 1
                if sq == move.to_square:
                    out[key + ("taken",)] += 1
                elif not was and winning(board, sq, white):
                    out[key + ("newly attacked",)] += 1
        fresh = {}
        views = {True: observation(board, True), False: observation(board, False)}
        for sq, p in board.piece_map().items():
            seen = views[not p.color][sq] != "?"
            if sq == move.to_square and p.color == white:
                fresh[sq] = seen or capture
            elif castling and p.color == white and p.piece_type == chess.ROOK and sq not in known:
                fresh[sq] = seen
            else:
                fresh[sq] = known.get(sq, False) or seen
        known = fresh
    return out


if __name__ == "__main__":
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rating = ratings()
    if len(sys.argv) > 2 and sys.argv[2] == "own":
        import glob, json, os
        games = []
        for path in glob.glob(os.path.expanduser("~/fow-sprint/data/ladder/games/*.json")):
            d = json.load(open(path))
            we_white = d["white"] == "Preface"
            if (d["whiteVersion"] if we_white else d["blackVersion"]) != 9 or rating.get(d["black"] if we_white else d["white"], 0) < 1850:
                continue
            games.append({"moves": [f["move"] for f in d["frames"][1:]],
                          "label_white": "we move, their pieces" if we_white else "they move, our pieces",
                          "label_black": "they move, our pieces" if we_white else "we move, their pieces"})
    else:
        per = defaultdict(list)
        for g in load():
            if rating.get(g["white"], 0) >= 1850 and rating.get(g["black"], 0) >= 1850 and g["createdAt"] >= "2026-11-08":
                per[(g["white"], g["black"])].append(g)
        rng = random.Random(4)
        games = []
        for pair, gs in sorted(per.items()):
            rng.shuffle(gs)
            games += gs[:cap]
    total = Counter()
    with Pool(3) as pool:
        for c in pool.imap_unordered(scan, games, chunksize=8):
            total.update(c)
    print(f"{len(games)} games; per 1000 piece-turns at level material")
    for who in sorted({k[0] for k in total}):
        for name in (None, "queen", "rook", "bishop", "knight"):
            cells = []
            for status in ("known", "secret"):
                key = (who, status) if name is None else (who, status, name)
                n = total[key + ("turns",)]
                cells.append(f"{status}: {n:7d} turns ({n / max(1, total[(who, 'known') + (() if name is None else (name,)) + ('turns',)] + total[(who, 'secret') + (() if name is None else (name,)) + ('turns',)]):4.0%}), newly attacked {1000 * total[key + ('newly attacked',)] / max(1, n):5.1f}, taken {1000 * total[key + ('taken',)] / max(1, n):5.1f}")
            print(f"   {who:24s} {name or 'all pieces':10s} " + " | ".join(cells))
