"""Beam search for a fixed opening book on the design half, on the group engine (pooled.py).

Candidates: quiet moves of our own men (legal with the opponent's men off the board) that teams rated 1850+
play among their first 12 own moves of that colour.  Two objectives are tracked for every node:
  single: W - L per 100 design crossings (one crossing per game, as cross.py) -- the pre-registered one;
  pooled: W - L per 100 of pooled mass (a team's games with the same observation history share their moves).
Either is cut to steps of STEP (differences inside the noise are ties) and tied nodes are ordered by the mean
true-board value of everything that is not a W or an L (stopped: at the stop; running: where it stands) -- a
depth-1 search during the beam search, depth 4 only in the final report.  The beam keeps the best WIDTH nodes
by each objective (union), at most PER_KEY per placement of our men.
    python design2.py white|black WIDTH DEPTH [MIN_SHARE]
Workers each hold a share of the opponent teams.  One-off analysis code, not repository code.
"""
import json, os, pickle, sys, time
from collections import Counter
from multiprocessing import Pipe, Process
from pathlib import Path

import chess

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
WORKERS = int(os.environ.get("WORKERS", 3))
STEP = 0.25
PER_KEY = 2


def worker(conn, us, part, teams, n_teams):
    from cross import Game, stop_value
    from pooled import Acc, Engine, teams_of
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    games = [Game(g, not us) for g in data["pool"][part][not us]]
    by_team = {t: idx for t, idx in teams_of(games).items() if t in teams}
    engine = Engine(us, games)
    acc = Acc(us, 1)
    groups = engine.root(by_team, acc)
    scale = len(by_team) / n_teams                   # root() gave each of my teams 1/len(by_team)
    groups = [(S, mass * scale, arrived, members, team) for S, mass, arrived, members, team in groups]
    states = {0: groups}
    t0 = 0 if us else 1
    conn.send((acc.cnt, [m * scale for m in acc.mass], acc.vcnt, acc.vmass * scale, sum(len(idx) for idx in by_team.values())))

    def step(parent, depth, uci):
        acc = Acc(us, 1)
        new = engine.step(states[parent], t0 + 2 * depth, chess.Move.from_uci(uci), acc)
        acount = amass = vac = vam = 0.0
        for S, mass, arrived, members, team in new:
            value = stop_value(S, us, 1)
            acount += len(arrived); amass += mass
            vac += value * len(arrived); vam += value * mass
        return (acc.cnt, acc.mass, acc.vcnt, acc.vmass, acount, amass, vac, vam), new

    while True:
        cmd = conn.recv()
        if cmd[0] == "eval":
            conn.send([step(parent, depth, uci)[0] for parent, depth, uci in cmd[1]])
        elif cmd[0] == "make":
            out = []
            for parent, depth, uci, child in cmd[1]:
                summary, new = step(parent, depth, uci)
                states[child] = new
                out.append(summary)
            conn.send(out)
        elif cmd[0] == "drop":
            for key in cmd[1]:
                states.pop(key, None)
            conn.send(len(states))
        else:
            break


def allowed_moves(us, own=12, min_share=0.002):
    """UCI moves that teams rated 1850+ play among their first `own` own moves of colour `us` (since 2026-11-08),
    in at least `min_share` of their seat-games."""
    from load import load
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    strong = set(data["strong"])
    counts, total = Counter(), 0
    for g in load():
        if g["createdAt"] < "2026-11-08" or (g["white"] if us else g["black"]) not in strong:
            continue
        total += 1
        counts.update(set((g["moves"][0::2] if us else g["moves"][1::2])[:own]))
    return {u: c / total for u, c in counts.items() if c / total >= min_share}, total


def own_board(us, ucis):
    from sprint.starter_rules import FowBoard
    b = FowBoard()
    for sq, piece in list(b.piece_map().items()):
        if piece.color != us:
            b.remove_piece_at(sq)
    b.turn = us
    for u in ucis:
        b.push(chess.Move.from_uci(u))
        b.turn = us
        b.ep_square = None
    return b


def merge(replies):
    merged = []
    for parts in zip(*replies):
        cnt = [sum(x) for x in zip(*[p[0] for p in parts])]
        mass = [sum(x) for x in zip(*[p[1] for p in parts])]
        merged.append((cnt, mass) + tuple(sum(p[i] for p in parts) for i in range(2, 8)))
    return merged


def main():
    us = sys.argv[1] == "white"
    width, depth_max = int(sys.argv[2]), int(sys.argv[3])
    min_share = float(sys.argv[4]) if len(sys.argv) > 4 else 0.002
    part = os.environ.get("PART", "design")
    tag = os.environ.get("TAG", "")
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    teams = data["strong"]
    allowed, seat_games = allowed_moves(us, 12, min_share)
    name = "white" if us else "black"
    print(f"{name}: {part} half, beam {width} per objective, depth {depth_max}, {len(allowed)} allowed moves (share >= {min_share} of {seat_games} seat-games)", flush=True)
    conns = []
    for w in range(WORKERS):
        a, b = Pipe()
        Process(target=worker, args=(b, us, part, set(teams[w::WORKERS]), len(teams)), daemon=True).start()
        conns.append(a)
    roots = [c.recv() for c in conns]
    n = sum(r[4] for r in roots)
    root = {"id": 0, "moves": [], "cnt": [sum(x) for x in zip(*[r[0] for r in roots])], "mass": [sum(x) for x in zip(*[r[1] for r in roots])],
            "vcnt": sum(r[2] for r in roots), "vmass": sum(r[3] for r in roots)}

    def ask(kind, items):
        for c in conns:
            c.send((kind, items))
        replies = [c.recv() for c in conns]
        return None if kind == "drop" else merge(replies)

    beam, next_id, history, started = [root], 1, [], time.time()
    for depth in range(depth_max):
        requests, meta = [], []
        for node in beam:
            board = own_board(us, node["moves"])
            for move in board.generate_pseudo_legal_moves():
                uci = move.uci()
                if uci in allowed:
                    after = own_board(us, node["moves"] + [uci])
                    requests.append((node["id"], depth, uci))
                    meta.append((node, uci, (after.board_fen(), after.castling_rights)))
        results = ask("eval", requests)
        children = []
        for (node, uci, key), (cnt, mass, vcnt, vmass, acount, amass, vac, vam) in zip(meta, results):
            c = {"moves": node["moves"] + [uci], "cnt": [a + b for a, b in zip(node["cnt"], cnt)], "mass": [a + b for a, b in zip(node["mass"], mass)],
                 "vcnt": node["vcnt"] + vcnt, "vmass": node["vmass"] + vmass, "alive": acount, "alive_mass": amass, "key": key, "parent": node["id"]}
            c["single"] = 100.0 * (c["cnt"][0] - c["cnt"][1]) / n
            c["pooled"] = 100.0 * (c["mass"][0] - c["mass"][1])
            rest_n, rest_m = n - c["cnt"][0] - c["cnt"][1], 1.0 - c["mass"][0] - c["mass"][1]
            c["value_single"] = (c["vcnt"] + vac) / rest_n if rest_n else 0.0
            c["value_pooled"] = (c["vmass"] + vam) / rest_m if rest_m > 1e-9 else 0.0
            children.append(c)
        kept, seen = [], set()
        for objective, value in (("single", "value_single"), ("pooled", "value_pooled")):
            used, taken = Counter(), 0
            for child in sorted(children, key=lambda c: (round(c[objective] / STEP), c[value]), reverse=True):
                if used[child["key"]] >= PER_KEY:
                    continue
                used[child["key"]] += 1
                taken += 1
                if id(child) not in seen:
                    seen.add(id(child)); kept.append(child)
                if taken >= width:
                    break
        made = ask("make", [(c["parent"], depth, c["moves"][-1], next_id + i) for i, c in enumerate(kept)])
        for i, child in enumerate(kept):
            child["id"] = next_id + i
            assert abs(made[i][4] - child["alive"]) < 1e-9
        ask("drop", [node["id"] for node in beam])
        next_id += len(kept)
        beam = kept
        row = {"depth": depth + 1, "children": len(children), "seconds": round(time.time() - started),
               "beam": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k in ("moves", "cnt", "mass", "alive", "alive_mass", "single", "pooled", "value_single", "value_pooled")} for c in beam]}
        for c in row["beam"]:
            c["mass"] = [round(m, 5) for m in c["mass"]]
        history.append(row)
        bs = max(beam, key=lambda c: (round(c["single"] / STEP), c["value_single"]))
        bp = max(beam, key=lambda c: (round(c["pooled"] / STEP), c["value_pooled"]))
        print(f"depth {depth + 1:2d}: {len(children):5d} children, beam {len(beam):3d}, {time.time() - started:5.0f}s\n"
              f"   single best {bs['single']:+.2f}/100 (W {bs['cnt'][0]} L {bs['cnt'][1]} even {bs['cnt'][2]} div {bs['cnt'][3]} alive {bs['alive']:.0f}; pooled {bs['pooled']:+.2f}) value {bs['value_single']:+.1f} | {' '.join(bs['moves'])}\n"
              f"   pooled best {bp['pooled']:+.2f}/100 (W {100 * bp['mass'][0]:.2f} L {100 * bp['mass'][1]:.2f} unsupported {100 * bp['mass'][3]:.1f} alive {100 * bp['alive_mass']:.1f}; single {bp['single']:+.2f}) value {bp['value_pooled']:+.1f} | {' '.join(bp['moves'])}", flush=True)
        json.dump({"us": name, "n": n, "width": width, "allowed": allowed, "history": history}, open(HERE / f"design-{name}{tag}.json", "w"))
    for c in conns:
        c.send(("quit",))


if __name__ == "__main__":
    main()
