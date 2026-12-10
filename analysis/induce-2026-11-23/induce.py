"""Shared pieces of the induced-error study: what each side knows of the other's men through a game, and, for
the side to move, what every legal reply would cost it on the true board and whether it could have known.

A man is "in view" if the mover sees it now; "remembered" if the mover has had it in view on its present square
since it last moved (or it took a man there) but does not see it now; "at home" if it has never moved and is
not in view; "secret" otherwise.  A reply's cost is the most the other side then nets with one capture
(cheapest capturer, one recapture counted, a king left to be taken = 100) less what the reply itself takes;
its regret is the gap to the mover's best reply by that count.
One-off analysis code, not repository code."""
import chess
import numpy as np

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
KING_LOSS = 100
IN_VIEW, REMEMBERED, AT_HOME, SECRET = 0, 1, 2, 3
NONE, WALK_IN, OMISSION, OTHER = 0, 1, 2, 3
# columns of a reply row
COLUMNS = ("score", "gain", "loss", "regret", "kind", "status", "piece", "capture", "zone", "taker", "since", "king")


class Knowledge:
    """known[sq]: the other side knows a man stands on sq; moved[sq]: that man has moved; since[sq]: the ply of
    its last move (-1 if none).  push() returns the state after a move without changing this one."""

    def __init__(self, known, moved, since):
        self.known, self.moved, self.since = known, moved, since

    @classmethod
    def start(cls, board):
        squares = list(board.piece_map())
        return cls({sq: True for sq in squares}, {sq: False for sq in squares}, {sq: -1 for sq in squares})

    def push(self, board, move, after, ply, views):
        """`board` before `move`, `after` the board once it is played, `views` {colour: observation of after}."""
        white = board.turn
        capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
        castling = board.is_castling(move)
        known, moved, since = {}, {}, {}
        for sq, p in after.piece_map().items():
            seen = views[not p.color][sq] != "?"
            if sq == move.to_square and p.color == white:
                known[sq], moved[sq], since[sq] = seen or capture, True, ply
            elif castling and p.color == white and p.piece_type == chess.ROOK and sq not in self.known:
                known[sq], moved[sq], since[sq] = seen, True, ply
            else:
                known[sq], moved[sq], since[sq] = self.known.get(sq, False) or seen, self.moved.get(sq, True), self.since.get(sq, ply)
        return Knowledge(known, moved, since)

    def status(self, sq, view):
        if view[sq] != "?":
            return IN_VIEW
        if not self.known.get(sq, False):
            return SECRET
        return REMEMBERED if self.moved.get(sq, True) else AT_HOME


def threat(board, setter):
    """The most `setter` nets with one capture on `board`: (net, victim square, capturer square)."""
    mover = not setter
    best = (0, None, None)
    for sq, p in board.piece_map().items():
        if p.color != mover:
            continue
        takers = list(board.attackers(setter, sq))
        if not takers:
            continue
        if p.piece_type == chess.KING:
            return (KING_LOSS, sq, min(takers, key=lambda t: WORTH[board.piece_at(t).piece_type]))
        guarded = bool(board.attackers(mover, sq))
        if guarded:
            takers = [t for t in takers if board.piece_at(t).piece_type != chess.KING]
            if not takers:
                continue
        cheapest = min(takers, key=lambda t: WORTH[board.piece_at(t).piece_type])
        net = WORTH[p.piece_type] - (WORTH[board.piece_at(cheapest).piece_type] if guarded else 0)
        if net > best[0]:
            best = (net, sq, cheapest)
    return best


def opp_class(white, move):
    flip = 0 if white else 56
    return (move.from_square ^ flip) * 64 + (move.to_square ^ flip)


def replies(board, know, view, fow_moves, ply):
    """One record per (from, to) of the side to move: (move, row without the score).  Under-promotions are left out."""
    white = board.turn
    setter = not white
    standing = threat(board, setter)
    out = []
    for r in fow_moves(board):
        if r.promotion and r.promotion != chess.QUEEN:
            continue
        mover = board.piece_at(r.from_square)
        victim = board.piece_at(r.to_square)
        gain = WORTH[victim.piece_type] if victim else (1 if board.is_en_passant(r) else 0)
        if victim is not None and victim.piece_type == chess.KING:
            gain = KING_LOSS
        if r.promotion:
            gain += WORTH[chess.QUEEN] - 1
        after = board.copy(stack=False)
        after.push(r)
        loss, lost_sq, taker_sq = (0, None, None) if gain >= KING_LOSS else threat(after, setter)
        kind, status, taker, since = NONE, -1, 0, 0
        if loss > 0:
            if lost_sq == r.to_square or (board.is_castling(r) and after.piece_at(lost_sq).piece_type in (chess.KING, chess.ROOK)
                                           and board.piece_at(lost_sq) is None):
                kind = WALK_IN
            elif standing[0] >= loss and standing[1] == lost_sq:
                kind = OMISSION
            else:
                kind = OTHER
            # the capturer stands where it stood before the reply unless the reply took it (then another one)
            status = know.status(taker_sq, view)
            taker = after.piece_at(taker_sq).piece_type
            last = know.since.get(taker_sq, -1)
            since = ply - last if last >= 0 else 99
        rank = chess.square_rank(r.to_square) if white else 7 - chess.square_rank(r.to_square)
        out.append((r, [gain, loss, 0, kind, status, mover.piece_type, int(victim is not None), rank, taker, min(since, 99), int(loss >= KING_LOSS)]))
    best = max(row[0] - row[1] for _, row in out) if out else 0
    for _, row in out:
        row[2] = best - (row[0] - row[1])
    return out


BUCKETS = ("1", "2-3", "4-6", "7+", "king")
KINDS = ("walk-in", "left attacked", "other")
STATUS = ("in view", "remembered", "at home", "secret", "secret, just moved")
CELLS = len(BUCKETS) * len(KINDS) * len(STATUS)


def cells(rows):
    """Error cell of every reply row (regret bucket x how x what the mover knew of the taker), -1 for none."""
    regret, kind, status, since, king = rows[:, 3], rows[:, 4].astype(int), rows[:, 5].astype(int), rows[:, 10], rows[:, 11] > 0
    bucket = np.select([king, regret >= 7, regret >= 4, regret >= 2, regret >= 1], [4, 3, 2, 1, 0], -1)
    status = np.where((status == SECRET) & (since <= 1), 4, status)
    cell = (bucket * len(KINDS) + (kind - 1)) * len(STATUS) + status
    return np.where((bucket >= 0) & (kind > 0) & (rows[:, 2] > 0), cell, -1)


def cell_name(cell):
    return f"{BUCKETS[cell // (len(KINDS) * len(STATUS))]:4s} {KINDS[cell // len(STATUS) % len(KINDS)]:13s} {STATUS[cell % len(STATUS)]}"


def probabilities(rows, scale=1.0, weights=None):
    """P(reply) over the reply rows of one decision: the network's scores times `scale` plus the cell weights."""
    z = scale * rows[:, 0].astype(np.float64)
    if weights is not None:
        cell = cells(rows)
        z = z + np.where(cell >= 0, np.asarray(weights)[np.maximum(cell, 0)], 0.0)
    z = np.exp(z - z.max())
    return z / z.sum()


def cost(rows):
    """Points a reply gives away, capped at a queen: its regret when that is two points or more."""
    return np.minimum(rows[:, 3], 9.0) * (rows[:, 3] >= 2)
