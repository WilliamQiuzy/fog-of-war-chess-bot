"""What strong teams' moves look like beyond the evaluation: does a purpose (towards our king, towards our pieces,
out of our sight) explain the move played, and above all the moves the other side could not see?

Seats of the TOP teams of the leaderboard (PER_TEAM games each, the team's own moves), every legal move described
by a few numbers, a multinomial logit fitted to the move played; held-out log-loss on all moves and on the moves
that left the other side's view unchanged (the ones a belief has to guess).
    PYTHONPATH=. python move-model2.py PER_TEAM TOP OUT.npz
"""
import json, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

HOME = Path.home()
NAMES = ["eval/100", "capture", "check", "reply wins/100", "pawn", "knight", "bishop", "rook", "queen",
         "zone", "closer", "threat", "hidden", "escape", "castle", "advance", "lined up", "check next"]
MAX_MOVES = 112
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

def one_side(job):
    moves, white, team = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v4/eval.json")
    board = FowBoard(); out = []
    rng = random.Random(" ".join(moves[:12]))
    for ply, uci in enumerate(moves):
        played = chess.Move.from_uci(uci)
        if ply >= 6 and (ply % 2 == 0) == white and rng.random() < 0.5:
            legal = list(fow_moves(board))
            if played in legal and 2 <= len(legal) <= MAX_MOVES:
                rows = np.zeros((len(legal), len(NAMES)), dtype=np.float32)
                mover = board.turn
                enemy_king = board.king(not mover)
                zone = (chess.BB_KING_ATTACKS[enemy_king] | chess.BB_SQUARES[enemy_king]) if enemy_king is not None else 0
                view_before = observation(board, not mover)
                unseen = np.zeros(len(legal), dtype=bool)
                for i, move in enumerate(legal):
                    capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
                    piece = board.piece_at(move.from_square).piece_type
                    was_attacked = board.is_attacked_by(not mover, move.from_square)
                    before_targets = board.attacks_mask(move.from_square)
                    castle = board.is_castling(move)
                    board.push(move)
                    fen = board.fen()
                    own = board.king(mover)
                    if own is None or board.is_attacked_by(not mover, own):
                        rows[i, 0] = -30.0
                    else:
                        rows[i, 0] = -pywrap.evaluate(fen, weights) / 100.0
                        rows[i, 3] = pywrap.capture_gain(fen) / 100.0
                    rows[i, 1] = capture
                    rows[i, 2] = enemy_king is not None and board.piece_at(enemy_king) is not None and board.is_attacked_by(mover, enemy_king)
                    if piece <= 5:
                        rows[i, 3 + piece] = 1.0
                    after_targets = board.attacks_mask(move.to_square)
                    if piece != chess.KING and enemy_king is not None:
                        rows[i, 9] = bool(after_targets & zone) and not bool(before_targets & zone)
                        if piece != chess.PAWN:
                            rows[i, 10] = chess.square_distance(move.to_square, enemy_king) < chess.square_distance(move.from_square, enemy_king)
                        if piece in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                            df, dr = abs(chess.square_file(move.to_square) - chess.square_file(enemy_king)), abs(chess.square_rank(move.to_square) - chess.square_rank(enemy_king))
                            straight, diagonal = df == 0 or dr == 0, df == dr
                            rows[i, 16] = (straight and piece != chess.BISHOP) or (diagonal and piece != chess.ROOK)
                    threat = False
                    for target in chess.scan_forward(after_targets & ~before_targets & board.occupied_co[not mover]):
                        victim = board.piece_at(target).piece_type
                        if victim in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) and (WORTH[victim] > WORTH[piece] or not board.is_attacked_by(not mover, target)):
                            threat = True
                    rows[i, 11] = threat
                    if enemy_king is not None and piece != chess.KING and not rows[i, 2]:
                        board.push(chess.Move.null())
                        rows[i, 17] = any(board.gives_check(m) for m in board.generate_pseudo_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]))
                        board.pop()
                    view_after = observation(board, not mover)
                    unseen[i] = view_after == view_before
                    rows[i, 12] = (not capture) and view_after[move.to_square] == "?"
                    rows[i, 13] = was_attacked and not board.is_attacked_by(not mover, move.to_square)
                    rows[i, 14] = castle
                    step = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
                    rows[i, 15] = (step if mover else -step) / 7.0
                    board.pop()
                rows[:, 0] = np.maximum(rows[:, 0] - rows[:, 0].max(), -30.0)
                index = legal.index(played)
                out.append((rows, index, unseen.copy(), team))
        board.push(played)
    return out

def fit(x, mask, y, columns, steps=80):
    xs = torch.from_numpy(x[:, :, columns]); ms = torch.from_numpy(mask); ys = torch.from_numpy(y)
    w = torch.zeros(len(columns), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy((xs @ w).masked_fill(~ms, -1e9), ys)
        loss.backward(); return loss
    if columns:
        opt.step(closure)
    return w.detach().numpy()

def score(x, mask, y, columns, w):
    logits = torch.from_numpy(x[:, :, columns]) @ torch.from_numpy(w) if columns else torch.zeros(x.shape[:2])
    logits = logits.masked_fill(~torch.from_numpy(mask), -1e9)
    return float(torch.nn.functional.cross_entropy(logits, torch.from_numpy(y))) if len(y) else float("nan")

if __name__ == "__main__":
    per_team, top, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    if not out.exists():
        from sprint.data.replay_store import _shard_paths, iter_shard_records
        board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
        players = sorted((p for p in board["players"] if p.get("rating") is not None), key=lambda p: -p["rating"])[:top]
        names = {p["id"]: i for i, p in enumerate(players)}
        wanted = {p["id"]: [] for p in players}
        for shard in reversed(_shard_paths(HOME / "fow/data/replays", "compact")):
            for record in iter_shard_records(shard):
                if len(record["moves"]) < 24:
                    continue
                for key, white in (("whitePlayerId", True), ("blackPlayerId", False)):
                    team = record.get(key)
                    if team in wanted and len(wanted[team]) < per_team:
                        wanted[team].append((record["moves"], white, names[team]))
            if all(len(v) >= per_team for v in wanted.values()):
                break
        jobs = [job for v in wanted.values() for job in v]
        with ProcessPoolExecutor(max_workers=48) as pool:
            positions = [(g, *item) for g, game in enumerate(pool.map(one_side, jobs, chunksize=4)) for item in game]
        n = len(positions)
        x = np.zeros((n, MAX_MOVES, len(NAMES)), dtype=np.float32); mask = np.zeros((n, MAX_MOVES), dtype=bool)
        y = np.zeros(n, dtype=np.int64); game = np.zeros(n, dtype=np.int64); unseen = np.zeros((n, MAX_MOVES), dtype=bool); team = np.zeros(n, dtype=np.int64)
        for i, (g, rows, label, hidden, who) in enumerate(positions):
            x[i, :len(rows)] = rows; mask[i, :len(rows)] = True; y[i] = label; game[i] = g; unseen[i, :len(rows)] = hidden; team[i] = who
        np.savez_compressed(out, x=x, mask=mask, y=y, game=game, unseen=unseen, team=team)
    data = np.load(out)
    x, mask, y, game, unseen, team = data["x"], data["mask"], data["y"], data["game"], data["unseen"], data["team"]
    played_unseen = unseen[np.arange(len(y)), y]
    held = game % 4 == 0
    print(f"{len(y)} positions from {game.max() + 1} games; {mask.sum() / len(y):.1f} moves each; the move played left the other side's view unchanged in {played_unseen.mean():.0%}")
    # The belief's question: the other side saw nothing change, so the move was one of the unseen ones - which?
    xu, mu, yu, hu = x[played_unseen], unseen[played_unseen], y[played_unseen], held[played_unseen]
    print(f"among unseen moves: {len(yu)} positions, {mu.sum() / len(yu):.1f} unseen moves each; held out {hu.sum()}")
    base = [0, 2]
    extra = {"what the reply wins": [3], "piece moved": [4, 5, 6, 7, 8], "zone": [9], "closer": [10], "threat": [11], "castle": [14], "advance": [15], "lined up": [16], "check next": [17]}
    rows = [("uniform", []), ("evaluation alone at 0.75", None), ("evaluation, check (now, refitted)", base)] + [("+ " + k, base + v) for k, v in extra.items()]
    rows.append(("everything", base + [c for v in extra.values() for c in v]))
    rows.append(("everything but piece and advance", base + [3, 9, 10, 11, 14, 16, 17]))
    for title, columns in rows:
        if columns is None:
            columns, w = [0, 2], np.array([0.75, np.log(0.4)], dtype=np.float32)   # what v7 uses
        else:
            w = fit(xu[~hu], mu[~hu], yu[~hu], columns)
        print(f"  {title:36s} held-out log-loss {score(xu[hu], mu[hu], yu[hu], columns, w):.4f} | " + ", ".join(f"{NAMES[c]} {v:+.2f}" for c, v in zip(columns, w)))
    # per team: what the full model gains over the present one
    full = base + [c for v in extra.values() for c in v]
    w_full = fit(xu[~hu], mu[~hu], yu[~hu], full); w_now = np.array([0.75, np.log(0.4)], dtype=np.float32)
    tu = team[played_unseen]
    for who in sorted(set(tu.tolist())):
        pick = hu & (tu == who)
        if pick.sum() >= 50:
            print(f"    team {who:2d}: {pick.sum():4d} held-out unseen moves | now {score(xu[pick], mu[pick], yu[pick], [0, 2], w_now):.3f} | everything {score(xu[pick], mu[pick], yu[pick], full, w_full):.3f}")
