"""Group engine: the crossing of one book against all pooled games of an opponent team at once.

All crossings of a book that are still running and in which the opponent has made the same moves share one
simulated board, so they are one "group".  The engine yields two things from one walk:

* the per-game ("single") counts of cross.py -- every game is one crossing, a divergence ends it;
* a "pooled" estimate: the opponent's next move at an observation history is drawn from ALL archived games of
  that team whose observation history is identical (not only from one game), so a game that diverges hands its
  weight to the games of its team that still match.  Probability mass is lost ("unsupported") only when no
  archived game of the team has the history.  Every team starts with mass 1/teams.

Group = (board with us to move, mass, arrived games, members): `arrived` are the single crossings standing on
this board (the opponent played the same moves and its views matched before each of them), `members` those
whose view right after the opponent's last move also matched (the others diverge at its next turn).
One-off analysis code, not repository code.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cross import THRESHOLD, best_net, legal, material, obs_key, stop_value
from sprint.starter_rules import FowBoard

W, L, EVEN, DIVERGED, BOOK_END, BOOK_ILLEGAL, GAME_END, OPP_ILLEGAL = range(8)
MIN_PLIES = 20     # load() keeps games of at least 20 plies


class Acc:
    """Totals of one step (or one whole book): single counts and pooled mass by outcome, value sums."""
    __slots__ = ("cnt", "mass", "vcnt", "vmass", "rows", "support", "us", "depth")

    def __init__(self, us, depth=1, detail=False):
        self.cnt, self.mass = [0] * 8, [0.0] * 8
        self.vcnt = self.vmass = 0.0
        self.rows = [] if detail else None
        self.support = {}          # ply of the opponent's turn -> pooled mass that had support there
        self.us, self.depth = us, depth

    def add(self, code, count, mass, ply, S, team):
        if not count and not mass:
            return
        self.cnt[code] += count
        self.mass[code] += mass
        value = 0
        if code >= 2:
            value = stop_value(S, self.us, self.depth)
            self.vcnt += value * count
            self.vmass += value * mass
        if self.rows is not None:
            self.rows.append((team, code, ply, count, mass, value))


class Engine:
    def __init__(self, us, games, weights=None):
        self.us, self.opp = us, not us
        self.games = games
        self.w = weights if weights is not None else [1.0] * len(games)

    def root(self, by_team, acc):
        groups = []
        share = 1.0 / len(by_team)
        for team, indices in by_team.items():
            indices = [g for g in indices if self.w[g] > 0]
            S = FowBoard()
            if self.us:
                groups.append((S, share, indices, indices, team))
            else:
                wsum = sum(self.w[g] for g in indices)
                groups += self.opp_phase(S, share, indices, wsum, 0, team, acc)
        return groups

    def our_phase(self, group, t, move, acc):
        S, mass, arrived, members, team = group
        games, us, opp = self.games, self.us, self.opp
        n_arr = len(arrived)
        if t >= MIN_PLIES:
            ended = sum(1 for g in arrived if games[g].n <= t)
            if ended:
                acc.add(GAME_END, ended, 0.0, t, S, team)
                n_arr -= ended
        if not legal(S, move):
            acc.add(BOOK_ILLEGAL, n_arr, mass, t, S, team)
            return []
        S1 = S.copy(stack=False)
        S1.push(move)
        t1 = t + 1
        king = S1.king(us)
        if king is None or S1.is_attacked_by(opp, king):
            acc.add(L, n_arr, mass, t1, S1, team)
            return []
        net = best_net(S1)
        if net >= THRESHOLD:
            acc.add(L if material(S1, us) - net <= -THRESHOLD else EVEN, n_arr, mass, t1, S1, team)
            return []
        key = obs_key(S1, opp)
        match = [g for g in members if games[g].n >= t1 and games[g].keys[t1] == key]
        movers = [g for g in match if games[g].n > t1] if t1 >= MIN_PLIES else match
        diverged, ended = n_arr - len(match), len(match) - len(movers)
        wsum = sum(self.w[g] for g in movers)
        if wsum <= 0:
            acc.add(DIVERGED, diverged, mass, t1, S1, team)
            acc.add(GAME_END, ended, 0.0, t1, S1, team)
            return []
        acc.add(DIVERGED, diverged, 0.0, t1, S1, team)
        acc.add(GAME_END, ended, 0.0, t1, S1, team)
        acc.support[t1] = acc.support.get(t1, 0.0) + mass
        return self.opp_phase(S1, mass, movers, wsum, t1, team, acc)

    def opp_phase(self, S1, mass, movers, wsum, t1, team, acc):
        games, us, opp, w = self.games, self.us, self.opp, self.w
        by = {}
        for g in movers:
            by.setdefault(games[g].moves[t1], []).append(g)
        out = []
        t2 = t1 + 1
        for move, sub in by.items():
            share = mass * sum(w[g] for g in sub) / wsum
            if not legal(S1, move):
                acc.add(OPP_ILLEGAL, len(sub), share, t1, S1, team)
                continue
            S2 = S1.copy(stack=False)
            S2.push(move)
            king = S2.king(opp)
            if king is None or S2.is_attacked_by(us, king):
                acc.add(W, len(sub), share, t2, S2, team)
                continue
            net = best_net(S2)
            if net >= THRESHOLD:
                acc.add(W if material(S2, us) + net >= THRESHOLD else EVEN, len(sub), share, t2, S2, team)
                continue
            key = obs_key(S2, opp)
            out.append((S2, share, sub, [g for g in sub if games[g].keys[t2] == key], team))
        return out

    def step(self, groups, t, move, acc):
        out = []
        for group in groups:
            out += self.our_phase(group, t, move, acc)
        return out

    def run(self, book, by_team, acc):
        """Whole book (list of chess.Move); everything is added to acc.  Returns nothing."""
        groups = self.root(by_team, acc)
        t = 0 if self.us else 1
        for move in book:
            groups = self.step(groups, t, move, acc)
            t += 2
            if not groups:
                break
        for S, mass, arrived, members, team in groups:
            acc.add(BOOK_END, len(arrived), mass, t, S, team)


def teams_of(games):
    by = {}
    for i, g in enumerate(games):
        by.setdefault(g.team, []).append(i)
    return dict(sorted(by.items()))
