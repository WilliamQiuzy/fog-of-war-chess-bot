#!/usr/bin/env python3
"""Build the v14 candidate package: the live v13 ZIP with two opening rules in the bot file and nothing else.

    make-v14.py [OUT.zip]        the package
    make-v14.py --guard-only     v14a: the first rule alone
    make-v14.py --tree           the first rule's edits on the working tree's search_bot.py (where the tests run;
                                 the second rule was written in the tree by hand)

The guard: in the first SETUP_MOVES own moves the adviser is not asked about a move that puts our queen on a
square the other side attacks in QUEEN_RISK of the belief's weight or more (``queen_walk_ins``); the search's own
move plays unless another candidate wins.  Why: 1.e4 c5 2.Nc3 Nc6 3.d4 cxd4 4.Qxd4 Nxd4, three ladder games of
v12 and v13, all lost; the search chose 4.Nge2 and the adviser overruled it (README, "The adviser's queen").

Second rule (v14b, 12-07 evening): in the same moves a pawn does not step onto a square that only our queen
covers while a knight still at home can cover it first at most KNIGHT_MARGIN below the search's choice
(``knights_first``): 3.Nf3 before d4.  Why: the guard alone turns 4.Qxd4 into 4.Nge2, and the pawn on d4 then
takes the c3 knight, which may not move off the a5-e1 diagonal; 3.d4 taken scored 3 of 9 in v13's first 124 games
(README, "v13 at 124 games").  ``make-v14.py --guard-only`` builds v14a as it was (the guard alone).

As make-v13.py: the package's bot file is older than the working tree, so the change is a list of text edits
whose anchors must each occur exactly once; every other entry is copied byte for byte.  Nothing is uploaded here.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v13a-v3net-eval4-oppa-triangle-sf16.zip"
TREE = ROOT / "repo"
SEARCH_BOT = "sprint/bot/search_bot.py"

MARGIN = "SETUP_MARGIN = 0.25\n"
OVERRULE = "def overrule(chosen: str, candidates: Sequence[str], values: Mapping[str, float], veto: float) -> tuple[str, float]:\n"
CANDIDATES = '            candidates = self._candidates(decision["top"], searched)\n'
ADVICE = '                           "ms": round(answer.get("ms", spent)), "from": searched, "to": played, "gain": round(gain, 3)}\n'
ALIVE = "    def _candidates(self, top: list[dict], chosen: str) -> list[str]:\n"  # the method the new one goes before
SEARCH_EDITS = [
    (MARGIN,
     MARGIN
     + "# In the set-up's moves the adviser is not asked about a queen move onto a square that the other side attacks\n"
     "# in this share of the belief's weight or more.  It rates a lost queen little below a lost pawn (its win\n"
     "# probability is flat from two pawns down), and the belief knows a natural developing move it never saw for\n"
     "# 0.3 when it is there in most games: 4.Qxd4 into ...Nc6, three ladder games, all lost.\n"
     "QUEEN_RISK = 0.15\n"
     "RISK_PARTICLES = 1000  # the heaviest particles the share is counted on: milliseconds\n"),
    (OVERRULE,
     "def queen_walk_ins(candidates: Sequence[str], searched: str, view: str, particles: Sequence[tuple[str, float]],\n"
     "                   side: chess.Color, risk: float = QUEEN_RISK) -> list[str]:\n"
     '    """The candidates that put our queen on a square the other side attacks in ``risk`` of the belief or more.\n'
     "\n"
     "    ``view`` is our own view of the board (64 characters from a1), read only for where our queen stands;\n"
     "    the share is of the weight of the RISK_PARTICLES heaviest particles whose key names a position.  The\n"
     "    search's own move ``searched`` is never among them, and without a readable belief nothing is.\n"
     '    """\n'
     '    queen = "Q" if side == chess.WHITE else "q"\n'
     "    moves = [uci for uci in candidates\n"
     "             if uci != searched and len(view) == 64 and view[chess.parse_square(uci[:2])] == queen]\n"
     "    if not moves:\n"
     "        return []\n"
     "    from sprint.bot.engine_adviser import particle_board  # where the particle keys are read\n"
     "    heaviest = sorted(((key, weight) for key, weight in particles if math.isfinite(weight) and weight > 0.0),\n"
     "                      key=lambda particle: particle[1], reverse=True)[:RISK_PARTICLES]\n"
     "    attacked = {chess.parse_square(uci[2:4]): 0.0 for uci in moves}\n"
     "    total = 0.0\n"
     "    for key, weight in heaviest:\n"
     "        try:\n"
     "            board = particle_board(key)\n"
     "        except ValueError:\n"
     "            continue\n"
     "        total += weight\n"
     "        for square in attacked:\n"
     "            if board.is_attacked_by(not side, square):\n"
     "                attacked[square] += weight\n"
     "    if not total > 0.0:\n"
     "        return []\n"
     "    return [uci for uci in moves if attacked[chess.parse_square(uci[2:4])] >= risk * total]\n"
     "\n"
     "\n"
     + OVERRULE),
    (CANDIDATES,
     CANDIDATES
     + "            barred = self._barred(candidates, searched)\n"
     "            candidates = [move for move in candidates if move not in barred]\n"),
    (ADVICE,
     ADVICE
     + "            if barred:\n"
     '                self.advice["barred"] = barred\n'),
    (ALIVE,
     "    def _barred(self, candidates: list[str], searched: str) -> list[str]:\n"
     '        """The candidates the adviser is not asked about: in the set-up\'s moves, the queen\'s walk-ins."""\n'
     "        if self.moves >= SETUP_MOVES:\n"
     "            return []\n"
     '        return queen_walk_ins(candidates, searched, self.tracker.current or "", self.engine.particles(), self.side)\n'
     "\n"
     + ALIVE),
]
SETUP_MOVE = "        self.setup_move: str | None = None  # this turn's move, when it is the set-up's\n"
TURN = "        move, stats, self.setup_move, self.advice = None, {}, None, None\n"
ADVISED = "                    uci = self._advise(searched, budget * self.adviser_plan.share, legal)\n"
FALLBACK = "            move, self.setup_move, self.advice = self._fallback(legal), None, None\n"
LOGGED = '            line["eng"] = self.advice\n'
RISK = "RISK_PARTICLES = 1000  # the heaviest particles the share is counted on: milliseconds\n"
KNIGHT_EDITS = [  # after SEARCH_EDITS, on their result
    (RISK,
     RISK
     + "# In the set-up's moves a pawn does not step onto a square that none of our men covers but the queen while a\n"
     "# knight still at home can cover it first and the search rates that knight move this near its own choice.  A\n"
     "# pawn that takes there leaves the queen to take back into a knight we never saw (4.Qxd4 Nxd4), or attacks\n"
     "# the c3 knight, which may not move off the a5-e1 diagonal: 3.d4 taken scored 3 of 9 on the ladder (v13).\n"
     "# Just under a pawn: on the ladder's clock the search has 3.Nf3 0.11 below 3.d4 with nothing of Black's in\n"
     "# sight, and 2.Nf3 0.18 below 2.d4 after 1.e4 e5, which stays the search's and the adviser's business.\n"
     "KNIGHT_MARGIN = 0.15\n"),
    (OVERRULE,
     "def knights_first(pawn_move: str, view: str, side: chess.Color) -> list[str]:\n"
     '    """The moves of our knights still at home that cover the square the pawn\'s step ``pawn_move`` goes to.\n'
     "\n"
     "    Only when, after the step, the queen is the one man of ours that covers the square (the king does not\n"
     "    count); [] for any other move.  ``view`` is our own view of the board, read for our men alone.\n"
     '    """\n'
     "    move = chess.Move.from_uci(pawn_move)\n"
     '    pawn, knight = ("P", "N") if side == chess.WHITE else ("p", "n")\n'
     '    if len(view) != 64 or view[move.from_square] != pawn or view[move.to_square] != "-":\n'
     "        return []\n"
     "    board = chess.Board(None)\n"
     "    for square, symbol in enumerate(view):\n"
     "        if symbol.isalpha() and symbol.isupper() == (side == chess.WHITE):\n"
     "            board.set_piece_at(square, chess.Piece.from_symbol(symbol))\n"
     "    board.set_piece_at(move.to_square, board.remove_piece_at(move.from_square))\n"
     "    covering = {board.piece_type_at(square) for square in board.attackers(side, move.to_square)} - {chess.KING}\n"
     "    if covering != {chess.QUEEN}:\n"
     "        return []\n"
     "    near = chess.BB_KNIGHT_ATTACKS[move.to_square]  # from these squares a knight covers it\n"
     "    return sorted(chess.Move(home, square).uci()\n"
     "                  for home, symbol in HOME.items() if symbol == knight and view[home] == knight\n"
     "                  for square in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[home] & near)\n"
     "                  if not (view[square].isalpha() and view[square].isupper() == (side == chess.WHITE)))\n"
     "\n"
     "\n"
     + OVERRULE),
    (SETUP_MOVE,
     SETUP_MOVE
     + "        self.deferred: str | None = None  # this turn's pawn move, when a knight went before it\n"),
    (TURN,
     TURN
     + "        self.deferred = None\n"),
    (ADVISED,
     ADVISED
     + "                if self.setup_move is None:\n"
     "                    uci = self._knight_first(uci, searched)\n"),
    (FALLBACK,
     FALLBACK
     + "            self.deferred = None\n"),
    (ALIVE,
     "    def _knight_first(self, uci: str, searched: str) -> str:\n"
     '        """In the set-up\'s moves: the knight move that goes before the pawn\'s step ``uci``, else ``uci`` itself.\n'
     "\n"
     "        The knight move must be no riskier than the search's own choice ``searched``, searched to the end, at\n"
     "        most KNIGHT_MARGIN below it, and not onto a square a pawn in view takes on (``knights_first``).\n"
     '        """\n'
     "        if self.moves >= SETUP_MOVES:\n"
     "            return uci\n"
     "        try:\n"
     '            view = self.tracker.current or ""\n'
     '            table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}\n'
     "            ready = [table[move] for move in knights_first(uci, view, self.side)\n"
     "                     if move in table and self._worth_playing(table[move], table[searched], KNIGHT_MARGIN)\n"
     "                     and not self._into_a_pawn(move, view)]\n"
     "            if ready:\n"
     "                self.deferred = uci\n"
     '                return max(ready, key=self._score)["m"]\n'
     "        except Exception as error:  # noqa: BLE001 - the move stands\n"
     '            self._problem(f"knight first: {error!r}")\n'
     "        return uci\n"
     "\n"
     + ALIVE),
    (LOGGED,
     LOGGED
     + "        if self.deferred is not None:  # a knight went before this pawn move\n"
     '            line["deferred"] = self.deferred\n'),
]


def patched(name: str, text: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected once, found {text.count(old)} times: {old[:70]!r}")
        text = text.replace(old, new)
    compile(text, name, "exec")
    return text


def patch_tree() -> int:
    path = TREE / SEARCH_BOT
    text = path.read_text()
    if "def queen_walk_ins(" in text:
        raise SystemExit("the working tree already has the guard")
    path.write_text(patched(str(path), text, SEARCH_EDITS))
    print(f"patched {path}")
    return 0


def main() -> int:
    arguments = [argument for argument in sys.argv[1:] if argument != "--guard-only"]
    if arguments == ["--tree"]:
        return patch_tree()
    guard_only = "--guard-only" in sys.argv[1:]
    edits = SEARCH_EDITS if guard_only else SEARCH_EDITS + KNIGHT_EDITS
    name = "hybrid-v14a-v3net-eval4-oppa-triangle-sf16-queen.zip" if guard_only else "hybrid-v14b-v3net-eval4-oppa-triangle-sf16-queen-knight.zip"
    out = Path(arguments[0]).expanduser() if arguments else ROOT / "dist" / name
    if out.exists():
        raise SystemExit(f"{out} is there already: name another output")
    if out.resolve() == LIVE.resolve():
        raise SystemExit("the output is the live package")
    tree = (TREE / SEARCH_BOT).read_text()
    for _, new in edits:  # every line of the change stands word for word in the tree, where the tests run
        for line in new.splitlines():
            if line.strip() and line not in tree:
                raise SystemExit(f"not in the working tree: {line!r}")
    changed = []
    final, out = out, out.with_name(out.name + ".part")  # the name appears only once every check has passed
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == SEARCH_BOT:
                data = patched(info.filename, data.decode(), edits).encode()
                changed.append(info.filename)
            target.writestr(info, data, compress_type=info.compress_type)
    if changed != [SEARCH_BOT]:
        raise SystemExit(f"entries changed {changed}, expected {[SEARCH_BOT]}")
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out) as target:
        same = [name for name in source.namelist() if name != SEARCH_BOT and source.read(name) == target.read(name)]
        if source.namelist() != target.namelist() or len(same) != len(source.namelist()) - 1:
            raise SystemExit("an entry that should be untouched differs")
        if target.testzip() is not None:
            raise SystemExit("the new package does not read back")
    out.replace(final)
    print(f"{final}  {final.stat().st_size} bytes  sha256 {hashlib.sha256(final.read_bytes()).hexdigest()}")
    print(f"copied byte for byte: {len(same)} entries; changed: {changed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
