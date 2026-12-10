#!/usr/bin/env python3
"""A real chess engine on our own belief, at full size: the scientist's pilot E1 with its control arms.

    PYTHONPATH=~/fow-sprint/repo python e1x.py OUT_DIR [WORKERS=88] [MID_GAMES=300] [SEED=17]

Version-10 ladder games (all against teams rated 1850 or more, and MID_GAMES of the others) are
replayed through the live bot's belief.  Every model in the bot was fitted on games up to
2026-11-20 and the test games were played from 2026-11-21 on; a game outside that is refused.

At sampled decisions (from ply 12: every one when ahead by 2+, every third at level material,
every fifth when behind by 2+) the move really played is set against what other selectors would
have played ON THE SAME BELIEF:

  s16d8, s16d8a   Stockfish depth 8 on the 16 heaviest particles, weight-averaged win probability
                  after the bot's king rule (the pilot's arm); `a`: its risk-averse aggregate
  s16d6, s32d6, s64d6   the same at depth 6 on 16, 32 and 64 particles
  own, own16      our own engine replayed with the live settings, and with max_search_particles=16
                  (the control: is it the engine, or only "fewer particles, searched deeper"?)
  s16d8c          the form that can be shipped: Stockfish's best among the replayed search's own six
                  best moves (those still in contention and no likelier to lose the king than its pick)

Every move named is judged on the TRUE board by Stockfish depth 10: win probability before the
move less win probability after it.  The veto form (keep the played move unless the engine rates
it some margin below its own pick) is worked out by the reader from the values stored here.
One line per decision in OUT_DIR/GAME.jsonl; a game's file is written when the game is done, so a
rerun skips finished games.  One-off analysis script.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.engine

ROOT = Path.home() / "fow-sprint"
V10 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
       "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
       "prior_threads": 1, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
       "unaware": 0.3}
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
FIRST_PLY = 12
AVERSION = 3.0
FRONT = 200            # particles the king rule looks at
JUDGE_DEPTH = 10
FITTED_UNTIL = "2026-11-20"   # the last day any model in the bot saw
SCALE = 0.5            # the replayed bot's time, as in the ladder-replay judge
STRONG = 1850.0
SF = shutil.which("stockfish") or next((p for p in ("/usr/games/stockfish", "/opt/homebrew/bin/stockfish") if os.path.exists(p)), None)


def wp(cp: float) -> float:
    cp = max(-1500.0, min(1500.0, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def material(board: chess.Board, white: bool) -> int:
    return sum(value * (len(board.pieces(kind, white)) - len(board.pieces(kind, not white))) for kind, value in VAL.items())


def particle_board(key: str) -> chess.Board:
    squares, turn, castling, ep = key.split("/")
    board = chess.Board(None)
    for square, symbol in enumerate(squares):
        if symbol.isalpha():
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.turn = turn == "w"
    board.set_castling_fen(castling if castling != "-" else "-")
    board.ep_square = None if ep == "-" else chess.parse_square(ep)
    return board


def king_lost(board: chess.Board, move: chess.Move) -> bool:
    """After `move` (by the referee's rules) the mover's king can be taken."""
    after = board.copy(stack=False)
    mover = after.turn
    after.push(move)
    king = after.king(mover)
    return king is None or after.is_attacked_by(not mover, king)


class Fish:
    """One Stockfish process; a position it refuses restarts it and counts as no answer."""

    def __init__(self) -> None:
        self.engine = None
        self.start()

    def start(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci(SF)
        self.engine.configure({"Threads": 1, "Hash": 32})

    def restart(self) -> None:
        self.quit()
        self.start()

    def multi(self, board: chess.Board, depth: int) -> dict[str, int] | None:
        """{uci: centipawns for the mover} for every chess-legal move."""
        legal = list(board.legal_moves)
        if not legal:
            return {}
        try:
            infos = self.engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=depth), multipv=len(legal))
        except Exception:  # noqa: BLE001 - an illegal position or a dead engine: no answer
            self.restart()
            return None
        return {info["pv"][0].uci(): info["score"].pov(board.turn).score(mate_score=10000) for info in infos if info.get("pv")}

    def single(self, board: chess.Board, depth: int) -> int | None:
        try:
            info = self.engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=depth))
        except Exception:  # noqa: BLE001
            self.restart()
            return None
        return info["score"].pov(board.turn).score(mate_score=10000)

    def quit(self) -> None:
        try:
            self.engine.quit()
        except Exception:  # noqa: BLE001
            pass


def fish_arms(fish: Fish, particles, legal) -> tuple[dict, dict]:
    """(picks by arm, numbers kept for the reader) from Stockfish on the heaviest particles."""
    total = sum(w for _, w in particles) or 1.0
    ranked = sorted(particles, key=lambda item: -item[1])
    boards, loss = {}, {m.uci(): 0.0 for m in legal}
    front = ranked[:FRONT]
    front_total = sum(w for _, w in front) or 1.0
    for key, weight in front:
        try:
            board = particle_board(key)
        except Exception:  # noqa: BLE001 - a key that is no position
            continue
        boards[key] = board
        for m in legal:
            if m in board.pseudo_legal_moves and king_lost(board, m):
                loss[m.uci()] += weight / front_total
    least = min(loss.values())
    allowed = [m.uci() for m in legal if loss[m.uci()] <= least + 1e-9]

    def scores_of(depth: int, count: int) -> list[tuple[float, chess.Board, dict]]:
        out = []
        for key, weight in ranked[:count]:
            board = boards.get(key)
            if board is None:
                continue
            scores = fish.multi(board, depth)
            if scores is not None:
                out.append((weight, board, scores))
        return out

    def values(rows) -> tuple[dict, dict]:
        mean, averse, mass = {u: 0.0 for u in loss}, {u: 0.0 for u in loss}, 0.0
        for weight, board, scores in rows:
            mass += weight
            worst = min(scores.values()) if scores else -10000
            for m in legal:
                u = m.uci()
                if u in scores:
                    p = wp(scores[u])
                elif m in board.pseudo_legal_moves and king_lost(board, m):
                    p = 0.0
                else:   # legal by the referee, not in chess (castling out of an attack): as the worst listed
                    p = wp(worst)
                mean[u] += weight * p
                averse[u] += weight * math.exp(-AVERSION * (2.0 * p - 1.0))
        if mass <= 0.0:
            return {}, {}
        return {u: v / mass for u, v in mean.items()}, averse

    deep = scores_of(8, 16)
    shallow = scores_of(6, 64)
    picks, kept = {}, {"least_loss": round(least, 4), "coverage16": round(sum(w for _, w in ranked[:16]) / total, 4),
                       "coverage64": round(sum(w for _, w in ranked[:64]) / total, 4), "allowed": len(allowed)}
    mean8, averse8 = values(deep)
    if mean8:
        picks["s16d8"] = max(allowed, key=lambda u: mean8[u])
        picks["s16d8a"] = min(allowed, key=lambda u: averse8[u])
        kept["v8"] = {u: round(v, 4) for u, v in mean8.items()}
    for name, count in (("s16d6", 16), ("s32d6", 32), ("s64d6", 64)):
        mean6, _ = values(shallow[:count])
        if mean6:
            picks[name] = max(allowed, key=lambda u: mean6[u])
    return picks, kept


def one(job) -> tuple[str, int, float]:
    path, white, out_dir = job
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    started = time.time()
    torch.set_num_threads(1)
    game = json.loads(Path(path).read_text())
    if game["createdAt"][:10] <= FITTED_UNTIL:
        raise SystemExit(f"{path}: played {game['createdAt'][:10]}, inside the models' training days")
    side, frames = "white" if white else "black", game["frames"]
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    players = {name: HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), budget_scale=SCALE, options={**V10, **extra},
                                  guidance={"weight_strength": 0.0}, eval_weights=weights, opponent_net=opponent)
               for name, extra in (("own", {}), ("own16", {"max_search_particles": 16}))}
    fish = Fish()
    truth = FowBoard()
    rows, seen = [], {"level": 0, "behind": 0}
    for t, frame in enumerate(frames):
        if t:
            truth.push(chess.Move.from_uci(frame["move"]))
        if truth.king(True) is None or truth.king(False) is None or t + 1 >= len(frames):
            break
        for player in players.values():
            player.observe(frame[side])
        if (t % 2 == 0) != white:
            continue
        clock = frame["clocks"][0 if white else 1]
        actual = frames[t + 1]["move"]
        mat = material(truth, white)
        take = False
        if t >= FIRST_PLY and all(p.engine is not None for p in players.values()):
            if mat >= 2:
                take = True
            elif mat >= -1:
                seen["level"] += 1
                take = seen["level"] % 3 == 0
            else:
                seen["behind"] += 1
                take = seen["behind"] % 5 == 0
        before_cp = fish.single(truth, JUDGE_DEPTH) if take else None
        if take and before_cp is None:      # their king stands to be taken, or no position for an engine: not judged
            take = False
        picks = {}
        for name, player in players.items():
            if take:
                picks[name] = player.choose(clock).uci()
            else:
                player._clock, player._outputs = clock, None
                player._update_belief(clock)
        if take and all(p.engine is not None for p in players.values()):
            engine = players["own"].engine
            particles = engine.particles()
            total = sum(w for _, w in particles) or 1.0
            truth_weight = engine.weight_of(truth.fen())
            legal = fow_moves(truth)
            fished, kept = fish_arms(fish, particles, legal)
            picks.update(fished)
            table = {entry["m"]: entry for entry in engine.last_decision().get("top", [])}
            mine = table.get(picks["own"])
            cands = []
            if mine is not None and kept.get("v8"):
                cands = sorted((u for u, e in table.items() if e.get("f", 1) and e["l"] <= mine["l"] and u in kept["v8"]),
                               key=lambda u: -table[u].get("q", table[u]["v"]))[:6]
                if picks["own"] in kept["v8"] and picks["own"] not in cands:
                    cands = cands[:5] + [picks["own"]]
                if cands:
                    picks["s16d8c"] = max(cands, key=lambda u: kept["v8"][u])
            judged = {}

            def after(uci: str):
                if uci not in judged:
                    move = chess.Move.from_uci(uci)
                    if king_lost(truth, move):
                        judged[uci] = [0.0, True]
                    else:
                        board = truth.copy(stack=False)
                        board.push(move)
                        if board.king(not white) is None:
                            judged[uci] = [1.0, False]
                        else:
                            cp = fish.single(board, JUDGE_DEPTH)
                            judged[uci] = [None if cp is None else round(1.0 - wp(cp), 4), False]
                return judged[uci]

            v8 = kept.pop("v8", {})
            row = {"id": Path(path).stem, "ply": t, "mat": mat, "particles": len(particles),
                   "truth": round(truth_weight / total, 6) if truth_weight > 0 else 0.0, "before": round(wp(before_cp), 4),
                   "actual": actual, "actual_after": after(actual), "picks": picks,
                   "after": {name: after(uci) for name, uci in picks.items()},
                   "v8_actual": v8.get(actual), "v8_pick": v8.get(picks.get("s16d8", "")), "v8_own": v8.get(picks.get("own", "")),
                   "v8_cand": v8.get(picks.get("s16d8c", "")), "cands": len(cands), **kept}
            rows.append(row)
        for player in players.values():
            player.record(chess.Move.from_uci(actual))
    fish.quit()
    out = Path(out_dir) / f"{Path(path).stem}.jsonl"
    part = out.with_suffix(".part")
    part.write_text("".join(json.dumps(row) + "\n" for row in rows))
    part.rename(out)
    return Path(path).stem, len(rows), time.time() - started


def main() -> None:
    out_dir = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 88
    mid_games = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 17
    if SF is None:
        raise SystemExit("no stockfish on this machine")
    out_dir.mkdir(parents=True, exist_ok=True)
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    strong, mid, early = [], [], 0
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10:
            continue
        if g["createdAt"][:10] <= FITTED_UNTIL:
            early += 1
            continue
        other = rating.get(g["black"] if white else g["white"], 0.0)
        (strong if other >= STRONG else mid).append((str(path), white, str(out_dir)))
    random.Random(seed).shuffle(mid)
    jobs = [job for job in strong + mid[:mid_games] if not (out_dir / f"{Path(job[0]).stem}.jsonl").exists()]
    random.Random(seed).shuffle(jobs)
    jobs = jobs[:int(os.environ.get("E1X_LIMIT", 0)) or None]      # a few games only, for a trial run
    (out_dir / "games.json").write_text(json.dumps({"strong": [Path(j[0]).stem for j in strong], "mid": [Path(j[0]).stem for j in mid[:mid_games]],
                                                     "refused_as_too_early": early, "stockfish": SF}))
    print(f"{len(strong)} games against {STRONG:.0f}+ teams, {min(mid_games, len(mid))} against the others; {len(jobs)} to do; {early} refused as too early; {SF}", flush=True)
    started, decisions = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, job) for job in jobs]
        for count, future in enumerate(as_completed(futures), 1):
            name, rows, seconds = future.result()
            decisions += rows
            print(f"{count}/{len(jobs)} {name}: {rows} decisions in {seconds:.0f} s | {decisions} decisions, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
