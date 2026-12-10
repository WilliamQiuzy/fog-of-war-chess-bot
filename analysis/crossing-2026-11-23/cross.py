"""Crossing simulation: our fixed opening book against the opponent's side of an archived game.

The opponent's recorded move is an exact sample of its play for as long as every observation it has been sent
equals the one it was sent in the archived game.  The referee sends BOTH players an observation before EVERY
ply (starter/README.md, run_match), so the opponent's view is compared before its own moves and also right
after them (before ours).  One-off analysis code, not repository code.
"""
import chess
from chess import BB_ALL, BB_PAWN_ATTACKS, BB_RANKS, BB_SQUARES, scan_reversed

from sprint.search import pywrap
from sprint.starter_rules import FowBoard

MAX_OWN = 15                 # longest book, in own moves
MAX_PLY = 2 * MAX_OWN + 2
THRESHOLD = 200
EVENTS = True               # the sanity test turns the W/L checks off
CLIP = 1000                  # stop values are clipped to +-CLIP before averaging
RANK3, RANK4, RANK5, RANK6 = BB_RANKS[2], BB_RANKS[3], BB_RANKS[4], BB_RANKS[5]
RANK7, RANK2 = BB_RANKS[6], BB_RANKS[1]


def material(b, side):
    own, opp = b.occupied_co[side], b.occupied_co[not side]
    return (100 * ((b.pawns & own).bit_count() - (b.pawns & opp).bit_count())
            + 320 * ((b.knights & own).bit_count() - (b.knights & opp).bit_count())
            + 330 * ((b.bishops & own).bit_count() - (b.bishops & opp).bit_count())
            + 500 * ((b.rooks & own).bit_count() - (b.rooks & opp).bit_count())
            + 950 * ((b.queens & own).bit_count() - (b.queens & opp).bit_count()))


def visible(b, side):
    """Bitboard of the squares `side` sees: the referee's observation() without building the string."""
    own, occ = b.occupied_co[side], b.occupied
    opp = b.occupied_co[not side]
    vis = own
    for sq in scan_reversed(own & ~b.pawns):
        vis |= b.attacks_mask(sq)
    pawns = own & b.pawns
    for sq in scan_reversed(pawns):
        vis |= BB_PAWN_ATTACKS[side][sq] & opp
    if side:
        single = (pawns << 8) & ~occ & BB_ALL
        double = (single << 8) & ~occ & (RANK3 | RANK4)
    else:
        single = (pawns >> 8) & ~occ
        double = (single >> 8) & ~occ & (RANK6 | RANK5)
    vis |= single | double
    ep = b.ep_square
    if ep is not None and side == b.turn and not (occ & BB_SQUARES[ep]):
        if pawns & BB_PAWN_ATTACKS[not side][ep] & BB_RANKS[4 if side else 3]:
            vis |= BB_SQUARES[ep] | BB_SQUARES[ep - 8 if side else ep + 8]
    return vis


def obs_key(b, side):
    """Equal keys <=> equal observation strings."""
    vis = visible(b, side)
    return (vis, b.occupied_co[True] & vis, b.pawns & vis, b.knights & vis, b.bishops & vis, b.rooks & vis,
            b.queens & vis, b.kings & vis)


def key_string(b, side):
    vis = visible(b, side)
    return "".join((b.piece_at(sq).symbol() if b.piece_at(sq) else "-") if vis & BB_SQUARES[sq] else "?" for sq in range(64))


def legal(b, move):
    """move in fow_moves(b), without generating the other pieces' moves (is_pseudo_legal would also accept
    king-takes-rook castling notation, which the referee does not)."""
    return move in b.generate_pseudo_legal_moves(BB_SQUARES[move.from_square], BB_SQUARES[move.to_square])


def judge(truth, move):
    """Clean one-reply judge (seat-multi.py): (net, king_lost) of `move` for the side to move on the true board."""
    mover = truth.turn
    after = truth.copy(stack=False)
    after.push(move)
    king = after.king(mover)
    gained = material(after, mover) - material(truth, mover)
    if king is None or after.is_attacked_by(not mover, king):
        return gained - 1000, 1
    best = 0
    base = material(after, not mover)
    for reply in after.generate_pseudo_legal_moves():
        if not (reply.promotion or after.is_capture(reply)):
            continue                       # gains nothing, cannot raise `best`
        nxt = after.copy(stack=False)
        nxt.push(reply)
        their = nxt.king(not mover)
        if their is None or nxt.is_attacked_by(mover, their):
            continue
        got = material(nxt, not mover) - base
        if got > best:
            best = max(best, got - pywrap.capture_gain(nxt.fen()))
    return gained - best, 0


def best_net(b):
    """The most the side to move nets by the clean judge, over moves that gain at least THRESHOLD (0 if none)."""
    mover = b.turn
    big = b.occupied_co[not mover] & ~b.pawns & ~b.kings
    seen, best = set(), 0
    if big:
        for move in b.generate_pseudo_legal_moves(BB_ALL, big):
            seen.add(move)
            net = judge(b, move)[0]
            if net > best:
                best = net
    promo = b.pawns & b.occupied_co[mover] & (RANK7 if mover else RANK2)
    if promo:
        for move in b.generate_pseudo_legal_moves(promo, BB_ALL):
            if move not in seen:
                net = judge(b, move)[0]
                if net > best:
                    best = net
    return best


class Game:
    """The opponent's side of an archived game: its moves and every observation it was sent."""
    __slots__ = ("id", "team", "other", "opp_white", "moves", "keys", "n", "version")

    def __init__(self, g, opp_white, limit=MAX_PLY):
        self.id = g["id"]
        self.opp_white = opp_white
        self.team = g["white"] if opp_white else g["black"]
        self.other = g["black"] if opp_white else g["white"]
        self.version = g.get("whiteVersion" if opp_white else "blackVersion")
        self.n = len(g["moves"])
        self.moves = [chess.Move.from_uci(u) for u in g["moves"][:limit]]
        board = FowBoard()
        self.keys = [obs_key(board, opp_white)]
        for move in self.moves:
            board.push(move)
            self.keys.append(obs_key(board, opp_white))


def opp_turn(S, G, t, us, pend):
    """Opponent to move on S at ply t.  Returns (stop, pend): stop None means S advanced one ply."""
    opp = not us
    if pend or obs_key(S, opp) != G.keys[t]:
        return ("diverged", t, "", 0, 0), False
    if t >= G.n:
        return ("game_end", t, "", 0, 0), False
    move = G.moves[t]
    if not legal(S, move):
        return ("opp_illegal", t, "", 0, 0), False
    S.push(move)
    if not EVENTS:
        return None, obs_key(S, opp) != G.keys[t + 1]
    king = S.king(opp)
    if king is None or S.is_attacked_by(us, king):
        return ("W", t + 1, "king", material(S, us), 1000), False
    net = best_net(S)
    if net >= THRESHOLD:
        bal = material(S, us)
        return ("W" if bal + net >= THRESHOLD else "even", t + 1, "W", bal, net), False
    return None, obs_key(S, opp) != G.keys[t + 1]


def our_turn(S, G, t, us, move):
    """We are to move on S at ply t and play the book move.  Returns stop or None."""
    if t >= G.n:
        return ("game_end", t, "", 0, 0)
    if not legal(S, move):
        return ("book_illegal", t, "", 0, 0)
    S.push(move)
    if not EVENTS:
        return None
    king = S.king(us)
    if king is None or S.is_attacked_by(not us, king):
        return ("L", t + 1, "king", material(S, us), 1000)
    net = best_net(S)
    if net >= THRESHOLD:
        bal = material(S, us)
        return ("L" if bal - net <= -THRESHOLD else "even", t + 1, "L", bal, net)
    return None


def cross(book, us, G):
    """Full crossing.  book: list of chess.Move for colour `us`; G: Game whose opponent seat is `not us`.
    Returns (outcome, stop ply, literal label, balance, net, board at the stop)."""
    assert G.opp_white != us
    S = FowBoard()
    t, pend = 0, False
    if not us:
        stop, pend = opp_turn(S, G, 0, us, False)
        if stop:
            return stop + (S,)
        t = 1
    for move in book:
        stop = our_turn(S, G, t, us, move)
        if stop:
            return stop + (S,)
        t += 1
        stop, pend = opp_turn(S, G, t, us, pend)
        if stop:
            return stop + (S,)
        t += 1
    return ("book_end", t, "", 0, 0, S)


def stop_value(S, us, depth=4):
    """Full-information search value of the stop position from our side, clipped."""
    if S.king(True) is None or S.king(False) is None:
        return 0
    value = pywrap.debug_search(S.fen(), depth, 16 if depth >= 4 else 0, 2, 1)[0]
    value = value if S.turn == us else -value
    return max(-CLIP, min(CLIP, value))
