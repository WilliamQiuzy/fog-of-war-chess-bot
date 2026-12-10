"""A root rule fitted to a team's own choices: P(the team plays m) is proportional to exp(utility(m)), utility a
weighted sum of v9's own numbers for the move (score, king risk, the belief's material at risk) and of what the
mover can know of the move from its own view (piece moved, capture, how far forward, guarded or not, the queen's
distance from home ...).  Fitted on some games, judged on others (five folds by game): how often the rule picks
the team's move, and what its picks are worth on the true board, next to v9's and the team's.
    PYTHONPATH=. python fit-rule.py SEAT.jsonl [APPLY.jsonl ...]     (APPLY: other seats the fitted rule is tried in)
One-off analysis script, not repository code.
"""
import json, random, sys

import chess
import numpy as np
import torch

CLIP = 1500
NAMES = ["pawn", "knight", "bishop", "rook", "queen", "king"]
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
FEATURES = (["score", "king risk", "material at risk"] + ["moves a " + n for n in NAMES[1:]] +
            ["castles", "capture, value", "ranks forward", "goes back", "lands guarded", "lands on a square a piece in view attacks",
             "unguarded pieces after", "queen's rank from home after", "queen leaves home half", "piece value moved forward",
             "gives up a guard", "pawn two forward", "promotes"])


def view_board(fen):
    """The mover's own pieces and the enemy pieces it sees."""
    from sprint.starter_rules import FowBoard, observation
    truth = FowBoard(fen)
    white = truth.turn
    view = observation(truth, white)
    board = truth.copy()
    for sq, piece in list(truth.piece_map().items()):
        if piece.color != white and view[sq] == "?":
            board.remove_piece_at(sq)
    return board, white


def features(d):
    """One row per move in the table (v9's ordering), from the mover's knowledge only."""
    board, white = view_board(d["fen"])
    moves = list(d["table"])
    rows = []
    loose_now = sum(1 for sq, p in board.piece_map().items() if p.color == white and p.piece_type in (2, 3, 4, 5) and not board.is_attacked_by(white, sq))
    for uci in moves:
        q, v, l, gp, f = d["table"][uci]
        move = chess.Move.from_uci(uci)
        piece = board.piece_at(move.from_square)
        victim = board.piece_at(move.to_square)
        x = dict.fromkeys(FEATURES, 0.0)
        x["score"], x["king risk"], x["material at risk"] = q, l, gp
        if piece is None:
            rows.append([x[k] for k in FEATURES]); continue
        kind = piece.piece_type
        if kind != chess.PAWN:
            x["moves a " + NAMES[kind - 1]] = 1.0
        forward = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) * (1 if white else -1)
        x["castles"] = float(kind == chess.KING and abs(chess.square_file(move.to_square) - chess.square_file(move.from_square)) == 2)
        x["capture, value"] = float(VALUE[victim.piece_type]) if victim is not None and victim.color != white else 0.0
        x["ranks forward"] = float(forward)
        x["goes back"] = float(forward < 0)
        x["piece value moved forward"] = float(max(forward, 0) * VALUE[kind]) / 9.0
        x["pawn two forward"] = float(kind == chess.PAWN and abs(forward) == 2)
        x["promotes"] = float(move.promotion is not None)
        after = board.copy()
        try:
            after.push(move)
        except Exception:  # noqa: BLE001
            rows.append([x[k] for k in FEATURES]); continue
        x["lands guarded"] = float(after.is_attacked_by(white, move.to_square))
        x["lands on a square a piece in view attacks"] = float(after.is_attacked_by(not white, move.to_square))
        loose = sum(1 for sq, p in after.piece_map().items() if p.color == white and p.piece_type in (2, 3, 4, 5) and not after.is_attacked_by(white, sq))
        x["unguarded pieces after"] = float(loose)
        x["gives up a guard"] = float(loose > loose_now)
        queen = [sq for sq, p in after.piece_map().items() if p.color == white and p.piece_type == chess.QUEEN]
        if queen:
            rank = chess.square_rank(queen[0]) if white else 7 - chess.square_rank(queen[0])
            x["queen's rank from home after"] = float(rank)
            x["queen leaves home half"] = float(rank >= 4)
        rows.append([x[k] for k in FEATURES])
    return moves, np.array(rows, dtype=np.float32)


def prepare(path):
    games = [json.loads(line) for line in open(path)]
    out = []
    for g in games:
        rows = []
        for d in g["decisions"]:
            if d["played"] not in d["table"] or d["chosen"] not in d["table"] or d["truth"].get(d["played"], [0, 0, None])[2] is None:
                continue
            moves, x = features(d)
            least = min(d["table"][m][2] for m in moves)
            allowed = np.array([d["table"][m][2] <= least + 1e-9 for m in moves])
            rows.append({"d": d, "moves": moves, "x": x, "allowed": allowed, "y": moves.index(d["played"])})
        out.append(rows)
    return games[0]["team"], out


def fit(rows, scale, steps=400):
    """Weights of the conditional logit, by gradient descent on all decisions at once (rows padded to one width)."""
    width = max(len(r["moves"]) for r in rows)
    x = np.zeros((len(rows), width, len(FEATURES)), dtype=np.float32)
    mask = np.zeros((len(rows), width), dtype=bool)
    for i, r in enumerate(rows):
        x[i, :len(r["moves"])] = r["x"] / scale
        mask[i, :len(r["moves"])] = True
    x, mask = torch.tensor(x), torch.tensor(mask)
    y = torch.tensor([r["y"] for r in rows])
    w = torch.zeros(len(FEATURES), requires_grad=True)
    optimiser = torch.optim.Adam([w], lr=0.05)
    for _ in range(steps):
        optimiser.zero_grad()
        utility = (x @ w).masked_fill(~mask, -1e9)
        loss = torch.nn.functional.cross_entropy(utility, y) + 1e-4 * (w ** 2).sum()
        loss.backward()
        optimiser.step()
    return w.detach().numpy()


def pick(r, w, scale):
    utility = (r["x"] / scale) @ w
    utility = np.where(r["allowed"], utility, -1e9)   # the king rule stays: only the moves with the least king risk
    return r["moves"][int(np.argmax(utility))]


def report(label, rows, chooser):
    level = [r for r in rows if abs(r["d"]["balance"]) <= 2 and not r["d"]["in_check"]]
    def rate(sample):
        n = max(1, len(sample))
        picks = [(r, chooser(r)) for r in sample]
        truth = [r["d"]["truth"].get(m) for r, m in picks]
        ok = [(r, m, t) for (r, m), t in zip(picks, truth) if t is not None and t[2] is not None]
        piece = sum(t[0] <= -300 and not t[1] for _, _, t in ok)
        king = sum(t[1] for _, _, t in ok)
        deep = sum(max(-CLIP, min(CLIP, t[2])) for _, _, t in ok) / max(1, len(ok))
        same = sum(m == r["d"]["played"] for r, m in picks)
        return 1000 * piece / n, 1000 * king / n, deep, same / n
    p, k, deep, same = rate(level)
    pa, ka, _, same_all = rate(rows)
    print(f"   {label:26s} picks the team's move {same_all:.1%} (level {same:.1%}) | level: piece lost {p:5.1f}, king {k:4.1f} per 1000, depth-4 {deep:+.0f} | all: piece {pa:5.1f}, king {ka:4.1f}")


if __name__ == "__main__":
    team, games = prepare(sys.argv[1])
    everything = [r for g in games for r in g]
    scale = np.maximum(np.std(np.concatenate([r["x"] for r in everything]), axis=0), 1e-6)
    print(f"== {team}: {len(games)} games, {len(everything)} decisions")
    report("the team itself", everything, lambda r: r["d"]["played"])
    report("v9", everything, lambda r: r["d"]["chosen"])
    order = list(range(len(games)))
    random.Random(3).shuffle(order)
    folds = [order[k::5] for k in range(5)]
    held = {}
    for fold in folds:
        train = [r for i in order if i not in fold for r in games[i]]
        w = fit(train, scale)
        for i in fold:
            for r in games[i]:
                held[id(r)] = pick(r, w, scale)
    report("fitted rule, held out", everything, lambda r: held[id(r)])
    w = fit(everything, scale)
    print("   weights per standard deviation of the feature (fitted on all games):")
    for name, value, s in sorted(zip(FEATURES, w, scale), key=lambda t: -abs(t[1])):
        print(f"      {name:44s} {value:+.3f}   (per unit {value / s:+.4f})")
    json.dump({"features": FEATURES, "weights": [float(v) for v in w], "scale": [float(s) for s in scale]}, open(sys.argv[1].replace(".jsonl", "-rule.json"), "w"))
    for other in sys.argv[2:]:
        name, their = prepare(other)
        rows = [r for g in their for r in g]
        print(f"== the rule fitted to {team}, in {name}'s seat: {len(their)} games, {len(rows)} decisions")
        report("the team itself", rows, lambda r: r["d"]["played"])
        report("v9", rows, lambda r: r["d"]["chosen"])
        report(f"rule fitted to {team}", rows, lambda r: pick(r, w, scale))
