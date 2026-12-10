"""Does the network's hang head know something the belief does not?

For the move played and five other legal moves in every position of saved games (our side A):
the belief's expected material the reply wins, its chance of a piece or more, the hang head's
estimate (v4 network), and the truth.  Then held-out log-loss of "the reply wins a piece" from the
belief alone and from belief + network.   PYTHONPATH=. python hang-info.py GAMES OUT.json MATCH...
"""
import io, json, math, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np
import torch

TOP = 200

def one_game(path: str) -> list[dict]:
    from sprint.bot.hybrid_bot import HybridPlayer, move_hang
    from sprint.bot.model_io import load_net, predict
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard, fow_moves
    torch.set_num_threads(1)
    home = Path.home()
    model = load_net(home / "fow/runs/box-v3-risk-128x10/ckpt-best.pt")
    hang_model = load_net(home / "fow/runs/box-v4-hang-128x10/ckpt-best.pt")
    game = json.loads(Path(path).read_text())
    white = game["white"] == "A"
    side = "white" if white else "black"
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO())
    truth = FowBoard()
    frames = game["frames"]
    rng = random.Random(path)
    rows = []
    for t, frame in enumerate(frames):
        player.observe(frame[side])
        if t == len(frames) - 1:
            break
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            if player.engine is None or player._encoder is None:
                break
            legal = list(fow_moves(truth))
            hang = move_hang(predict(hang_model, player._encoder.inputs(clock)), legal, white)
            keys = [key for key, _ in player.engine.particles()]
            weights = player.engine.search_weights()
            order = sorted(range(len(keys)), key=lambda i: -weights[i])[:TOP]
            boards = [chess.Board(key_to_fen(keys[i])) for i in order]
            covered = sum(weights[i] for i in order)
            others = [move for move in legal if move != played]
            for move in [played] + rng.sample(others, min(5, len(others))):
                after = truth.copy()
                after.push(move)
                king = after.king(white)
                if king is None or after.is_attacked_by(not white, king):
                    continue  # the king is lost: another matter
                mean = big = 0.0
                for i, board in zip(order, boards):
                    board.push(move)
                    gain = pywrap.capture_gain(board.fen())
                    board.pop()
                    mean += weights[i] * gain
                    big += weights[i] * (gain >= 300)
                piece = truth.piece_at(move.from_square)
                rows.append({"game": path, "played": move == played, "piece": piece.symbol().lower() if piece else "?",
                             "particles": len(keys), "mean": mean / covered / 1000.0, "big": big / covered,
                             "net": hang[move.uci()], "true": pywrap.capture_gain(after.fen())})
            player.record(played)
        truth.push(played)
    return rows

def fit(x: np.ndarray, y: np.ndarray, steps: int = 3000) -> np.ndarray:
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    opt = torch.optim.LBFGS([w], max_iter=200)
    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w, yt)
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()

def loss(x, y, w):
    z = x @ w
    return float(np.mean(np.log1p(np.exp(-np.where(y > 0, z, -z)))))

if __name__ == "__main__":
    games, out, matches = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    if not out.exists():
        paths = [str(p) for m in matches for p in sorted((Path.home() / "fow/runs/arena" / m).glob("pair*-a?.json"))[:games]]
        with ProcessPoolExecutor(max_workers=8) as pool:
            rows = [row for game in pool.map(one_game, paths, chunksize=2) for row in game]
        out.write_text(json.dumps(rows))
    rows = json.loads(out.read_text())
    logit = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    names = sorted({r["game"] for r in rows})
    held = set(names[::3])
    def arrays(subset):
        big = np.array([r["big"] for r in subset]); mean = np.array([r["mean"] for r in subset]); net = np.array([r["net"] for r in subset])
        y = np.array([float(r["true"] >= 300) for r in subset])
        one = np.ones(len(subset))
        return {"belief": np.stack([one, logit(big), logit(mean)], 1), "network": np.stack([one, logit(net)], 1),
                "belief + network": np.stack([one, logit(big), logit(mean), logit(net)], 1)}, y
    for title, keep in (("all sampled moves", lambda r: True), ("moves played", lambda r: r["played"]),
                        ("queen and rook moves", lambda r: r["piece"] in "qr"), ("moves the belief calls safe (< 5%)", lambda r: r["big"] < 0.05)):
        train = [r for r in rows if r["game"] not in held and keep(r)]
        test = [r for r in rows if r["game"] in held and keep(r)]
        xs, y = arrays(train); xt, yt = arrays(test)
        base = float(np.mean(yt))
        const = -(base * math.log(base) + (1 - base) * math.log(1 - base)) if 0 < base < 1 else 0.0
        raw = float(np.mean(np.log1p(np.exp(-np.where(yt > 0, logit(np.array([r["big"] for r in test])), -logit(np.array([r["big"] for r in test])))))))
        print(f"{title}: {len(train)} train / {len(test)} held out, the reply wins a piece in {base:.1%}; log-loss constant {const:.4f}, belief as it is {raw:.4f}")
        for name in xs:
            w = fit(xs[name], y)
            print(f"    {name:18s} held-out log-loss {loss(xt[name], yt, w):.4f}   weights {np.round(w, 2).tolist()}")
