"""Does posture pay?  For games between teams rated 1700+ that are level (within a pawn) at ply PLY: the result
against each side's posture at that ply -- queen off its first two ranks, queen / rooks / bishops / knights in
the far half, unguarded pieces, own men the other side sees -- with team-version strength in the model, and the
effect split by whether the side's opponent is rated 1900+.  Logistic fit, bootstrap over games.
    PYTHONPATH=. python posture-fit.py PLY
One-off analysis code, not repository code."""
import pickle, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np
import torch

from load import load, ratings

PLY = int(sys.argv[1])
NAMES = ["queen off first two ranks", "queen in far half", "rooks in far half", "bishops in far half", "knights in far half",
         "unguarded pieces", "own men the other sees", "enemy men seen", "castled or king off e-file"]
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def posture(board, white, view_other, view_mine):
    f = [0.0] * len(NAMES)
    for sq, p in board.piece_map().items():
        if p.color != white:
            f[7] += view_mine[sq] != "?"
            continue
        f[6] += view_other[sq] != "?"
        rank = chess.square_rank(sq) if white else 7 - chess.square_rank(sq)
        if p.piece_type == chess.QUEEN:
            f[0] += rank >= 2; f[1] += rank >= 4
        elif p.piece_type == chess.ROOK:
            f[2] += rank >= 4
        elif p.piece_type == chess.BISHOP:
            f[3] += rank >= 4
        elif p.piece_type == chess.KNIGHT:
            f[4] += rank >= 4
        elif p.piece_type == chess.KING:
            f[8] += chess.square_file(sq) != 4
        if p.piece_type not in (chess.PAWN, chess.KING):
            f[5] += not board.attackers(white, sq)
    return f


def one(game):
    from sprint.starter_rules import FowBoard, observation
    if len(game["moves"]) < PLY + 4:
        return None
    board = FowBoard()
    for uci in game["moves"][:PLY]:
        board.push(chess.Move.from_uci(uci))
    if board.king(True) is None or board.king(False) is None:
        return None
    lead = sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
    if abs(lead) > 1:
        return None
    vw, vb = observation(board, True), observation(board, False)
    return posture(board, True, vb, vw), posture(board, False, vw, vb)


if __name__ == "__main__":
    games = load()
    rating = ratings()
    cache = Path(__file__).with_name(f"posture-{PLY}.pkl")
    if cache.exists():
        rows = pickle.load(open(cache, "rb"))
    else:
        with Pool(2) as pool:
            rows = pool.map(one, games, chunksize=64)
        pickle.dump(rows, open(cache, "wb"))
    keep = [i for i, r in enumerate(rows) if r is not None]
    counts = Counter()
    for g in games:
        counts[(g["white"], g["whiteVersion"])] += 1; counts[(g["black"], g["blackVersion"])] += 1
    key = lambda g, s: (g[s], g[s + "Version"]) if counts[(g[s], g[s + "Version"])] >= 40 else (g[s], "other")
    teams = sorted({key(games[i], s) for i in keep for s in ("white", "black")}, key=str)
    index = {t: i for i, t in enumerate(teams)}
    tw = torch.tensor([index[key(games[i], "white")] for i in keep]); tb = torch.tensor([index[key(games[i], "black")] for i in keep])
    fw = torch.tensor([rows[i][0] for i in keep]); fb = torch.tensor([rows[i][1] for i in keep])
    strong_b = torch.tensor([float(rating.get(games[i]["black"], 0) >= 1900) for i in keep])   # White's opponent is strong
    strong_w = torch.tensor([float(rating.get(games[i]["white"], 0) >= 1900) for i in keep])   # Black's opponent is strong
    y = torch.tensor([{"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[games[i]["result"]] for i in keep])
    K = len(NAMES)

    def fit(sel):
        strength = torch.zeros(len(teams), requires_grad=True)
        beta = torch.zeros(2, K, requires_grad=True)   # [against weaker, against 1900+]
        bias = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([strength, beta, bias], lr=1.0, max_iter=300, tolerance_grad=1e-7, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            white = (fw[sel] * (beta[0] * (1 - strong_b[sel])[:, None] + beta[1] * strong_b[sel][:, None])).sum(1)
            black = (fb[sel] * (beta[0] * (1 - strong_w[sel])[:, None] + beta[1] * strong_w[sel][:, None])).sum(1)
            z = bias + strength[tw[sel]] - strength[tb[sel]] + white - black
            loss = torch.nn.functional.binary_cross_entropy_with_logits(z, y[sel], reduction="sum") + 0.05 * (strength ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return beta.detach().numpy().copy()

    everything = torch.arange(len(keep))
    base = fit(everything)
    rng = np.random.default_rng(1)
    boots = np.array([fit(torch.tensor(rng.integers(0, len(keep), len(keep)))) for _ in range(24)])
    elo = 400 / np.log(10)
    print(f"ply {PLY}: {len(keep)} games level within a pawn; effect on the result in Elo per unit of the feature (90% interval); mean of the feature")
    means = fw.mean(0).numpy()
    for k, name in enumerate(NAMES):
        cells = []
        for s, label in ((0, "opponent below 1900"), (1, "opponent 1900+")):
            lo, hi = np.percentile(boots[:, s, k], [5, 95]) * elo
            cells.append(f"{label}: {base[s, k] * elo:+5.0f} ({lo:+5.0f} to {hi:+5.0f})")
        print(f"   {name:28s} mean {means[k]:4.2f} | " + " | ".join(cells))
