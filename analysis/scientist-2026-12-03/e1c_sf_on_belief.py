"""E1: would a real chess engine, run on OUR OWN belief, pick better moves than the live bot did?

Our v10 ladder games (already judged by sfjudge.py) are replayed through the live bot's belief alone (as
target2000-2026-11-28/belief-bands.py does).  At sampled decisions the K heaviest particles are each searched by
Stockfish (MultiPV over all moves, depth D); a move's value is the weight-averaged win probability, after the bot's own
lexicographic king rule (least weight of particles in which the move leaves the king to be taken).  The pick, and the
move the bot really played, are then judged on the TRUE board by Stockfish depth 10.

Nothing here knows the true position except the judge.  One process, engine threads kept low.
Usage: python e1_sf_on_belief.py JUDGED.jsonl OUT.jsonl [SECONDS=520] [K=16] [DEPTH=8] [LEVEL_EVERY=5]
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine

ROOT = Path.home() / "fow-sprint"
V10 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
       "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
       "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
       "unaware": 0.3, "weight_strength": 0}
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
FIRST_PLY = 12
AVERSION = 3.0
SF = '/opt/homebrew/bin/stockfish'


def wp(cp: float) -> float:
    cp = max(-1500.0, min(1500.0, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def material(board: chess.Board, white: bool) -> int:
    total = 0
    for piece_type, value in VAL.items():
        total += value * (len(board.pieces(piece_type, white)) - len(board.pieces(piece_type, not white)))
    return total


def particle_board(key: str) -> chess.Board:
    squares, turn, castling, ep = key.split('/')
    board = chess.Board(None)
    for square, symbol in enumerate(squares):
        if symbol.isalpha():
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.turn = turn == 'w'
    board.set_castling_fen(castling if castling != '-' else '-')
    board.ep_square = None if ep == '-' else chess.parse_square(ep)
    return board


class Judge:
    def __init__(self):
        self.engine = None
        self.start()

    def start(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(SF)
        self.engine.configure({'Threads': 1, 'Hash': 64})

    def restart(self):
        try:
            self.engine.quit()
        except Exception:
            pass
        self.start()

    def multi(self, board: chess.Board, depth: int):
        """{uci: cp from the mover's view} for every chess-legal move, or None if the engine refuses the position."""
        legal = list(board.legal_moves)
        if not legal:
            return {}
        try:
            infos = self.engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=depth), multipv=len(legal))
        except Exception:
            self.restart()
            return None
        out = {}
        for info in infos:
            pv = info.get('pv')
            if pv:
                out[pv[0].uci()] = info['score'].pov(board.turn).score(mate_score=10000)
        return out

    def single(self, board: chess.Board, depth: int):
        try:
            info = self.engine.analyse(chess.Board(board.fen()), chess.engine.Limit(depth=depth))
        except Exception:
            self.restart()
            return None
        return info['score'].pov(board.turn).score(mate_score=10000)

    def quit(self):
        try:
            self.engine.quit()
        except Exception:
            pass


def king_lost(board: chess.Board, move: chess.Move) -> bool:
    """After `move` (FoW rules) the mover's king can be taken."""
    after = board.copy(stack=False)
    mover = after.turn
    after.push(move)
    king = after.king(mover)
    return king is None or after.is_attacked_by(not mover, king)


def decide(judge: Judge, particles, legal, k: int, depth: int):
    """Return (pick by weighted mean, pick by the heaviest particle alone, info)."""
    total = sum(w for _, w in particles) or 1.0
    ranked = sorted(particles, key=lambda item: -item[1])
    head = ranked[:k]
    coverage = sum(w for _, w in head) / total
    # the king rule over a larger front of the belief (cheap), as the live bot's p_loss
    loss_weight = {m.uci(): 0.0 for m in legal}
    front = ranked[:200]
    front_total = sum(w for _, w in front) or 1.0
    boards = {}
    for key, weight in front:
        try:
            board = particle_board(key)
        except Exception:
            continue
        boards[key] = board
        for m in legal:
            if m in board.pseudo_legal_moves and king_lost(board, m):
                loss_weight[m.uci()] += weight / front_total
    least = min(loss_weight.values())
    allowed = [m for m in legal if loss_weight[m.uci()] <= least + 1e-9]
    value = {m.uci(): 0.0 for m in legal}
    averse = {m.uci(): 0.0 for m in legal}   # sum of w * exp(-a * utility), utility = 2 * wp - 1 (the live bot's `aversion`)
    weight_sum = 0.0
    top1_pick = None
    used = 0
    for index, (key, weight) in enumerate(head):
        board = boards.get(key)
        if board is None:
            continue
        scores = judge.multi(board, depth)
        if scores is None:
            continue
        used += 1
        weight_sum += weight
        fallback = min(scores.values()) if scores else -10000
        for m in legal:
            u = m.uci()
            if u in scores:
                p = wp(scores[u])
            elif m in board.pseudo_legal_moves and king_lost(board, m):
                p = 0.0
            else:  # legal here but not in chess (castling out of or through an attack): rare, score it as the worst listed
                p = wp(fallback)
            value[u] += weight * p
            averse[u] += weight * math.exp(-AVERSION * (2.0 * p - 1.0))
        if index == 0 and scores:
            best = max((u for u in scores if any(u == m.uci() for m in allowed)), key=lambda u: scores[u], default=None)
            top1_pick = best
    if weight_sum <= 0:
        return None, None, {'coverage': coverage, 'used': 0}
    for u in value:
        value[u] /= weight_sum
    pick = max(allowed, key=lambda m: value[m.uci()]).uci()
    careful = min(allowed, key=lambda m: averse[m.uci()]).uci()   # least mean exp(-a u) = highest entropic value
    return pick, top1_pick, {'coverage': round(coverage, 4), 'used': used, 'least_loss': round(least, 4),
                             'value_pick': round(value[pick], 4), 'averse': careful}


def main() -> None:
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves

    judged_path, out_path = sys.argv[1], sys.argv[2]
    limit = float(sys.argv[3]) if len(sys.argv) > 3 else 520.0
    k = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    depth = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    level_every = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    torch.set_num_threads(1)
    judged = [json.loads(line) for line in open(judged_path)]
    done = set()
    try:
        for line in open(out_path):
            done.add(json.loads(line)['id'])
    except FileNotFoundError:
        pass
    random.Random(17).shuffle(judged)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    judge = Judge()
    started = time.time()
    n_games = n_dec = 0
    with open(out_path, 'a') as out:
        for g in judged:
            if g['id'] in done:
                continue
            if time.time() - started > limit:
                break
            path = ROOT / 'data/ladder/games' / f"{g['id']}.json"
            game = json.loads(path.read_text())
            white = game['white'] == 'Preface'
            side = 'white' if white else 'black'
            frames = game['frames']
            player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), options=dict(V10), eval_weights=weights,
                                  opponent_net=opponent)
            truth = FowBoard()
            rows = []
            level_seen = 0
            for t, frame in enumerate(frames):
                if t:
                    truth.push(chess.Move.from_uci(frame['move']))
                if truth.king(True) is None or truth.king(False) is None or t + 1 >= len(frames):
                    break
                player.observe(frame[side])
                if (t % 2 == 0) != white:
                    continue
                clock = frame['clocks'][0 if white else 1]
                player._clock, player._outputs = clock, None
                player._update_belief(clock)
                actual = frames[t + 1]['move']
                mat = material(truth, white)
                take = False
                if t >= FIRST_PLY and player.engine is not None and g['cp'][t] is not None:
                    if mat >= 2:
                        take = not os.environ.get('E1_SKIP_AHEAD')
                    elif -1 <= mat <= 1:
                        level_seen += 1
                        take = level_seen % level_every == 0
                if take:
                    engine = player.engine
                    particles = engine.particles()
                    total = sum(w for _, w in particles) or 1.0
                    truth_weight = engine.weight_of(truth.fen())
                    legal = fow_moves(truth)
                    pick, top1, info = decide(judge, particles, legal, k, depth)
                    before = wp(g['cp'][t])
                    after_cp = g['cp'][t + 1] if t + 1 < len(g['cp']) else None

                    def judged_after(uci):
                        move = chess.Move.from_uci(uci)
                        if king_lost(truth, move):
                            return 0.0, True
                        board = truth.copy(stack=False)
                        board.push(move)
                        cp = judge.single(board, 10)
                        return (None if cp is None else 1.0 - wp(cp)), False

                    if after_cp is None:
                        actual_after, actual_king = (0.0, True) if king_lost(truth, chess.Move.from_uci(actual)) else (None, False)
                    else:
                        actual_after, actual_king = 1.0 - wp(after_cp), False
                    row = {'id': g['id'], 'ply': t, 'mat': mat, 'opp': g['opp'], 'opp_rating': g['opp_rating'], 'particles': len(particles),
                           'truth': round(truth_weight / total, 6) if truth_weight > 0 else 0.0, 'actual': actual, 'before': round(before, 4),
                           'actual_after': None if actual_after is None else round(actual_after, 4), 'actual_king': actual_king,
                           'pick': pick, 'top1': top1, **info}
                    for name, uci in (('pick', pick), ('top1', top1), ('averse', info.get('averse'))):
                        if uci is None:
                            continue
                        if uci == actual and actual_after is not None:
                            row[name + '_after'], row[name + '_king'] = round(actual_after, 4), actual_king
                        else:
                            value, king = judged_after(uci)
                            row[name + '_after'], row[name + '_king'] = (None if value is None else round(value, 4)), king
                    rows.append(row)
                player.record(chess.Move.from_uci(actual))
            for row in rows:
                out.write(json.dumps(row) + '\n')
            out.write(json.dumps({'id': g['id'], 'done': True, 'decisions': len(rows)}) + '\n')
            out.flush()
            n_games += 1
            n_dec += len(rows)
            print(f"{n_games} {g['id']}: {len(rows)} decisions, {time.time() - started:.0f} s", flush=True)
    judge.quit()
    print('games', n_games, 'decisions', n_dec)


if __name__ == '__main__':
    main()
