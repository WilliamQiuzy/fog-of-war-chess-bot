#!/usr/bin/env python3
"""Build the v11 candidate package: the live v10 ZIP with the Black opening set-up and nothing else.

    make-v11.py [OUT.zip]

The live package's two bot files are older than the working tree, which has since gained code that
was never shipped.  So the set-up is carried over as text edits to the package's own files (every
anchor must occur exactly once there, and every inserted fragment must stand word for word in the
working tree, where the tests run); ``run.sh`` gains ``--repertoire slav``; every other entry is
copied byte for byte.  Nothing is uploaded here.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v9g-v3net-eval4-oppa.zip"
TREE = ROOT / "repo"
SEARCH_BOT, HYBRID_BOT, RUN = "sprint/bot/search_bot.py", "sprint/bot/hybrid_bot.py", "run.sh"

# (text in the live file, text that replaces it); "+" entries are checked against the working tree.
SEARCH_EDITS = [
    ("[--variety N] [--book N] [--option NAME=VALUE ...]",
     "[--variety N] [--book N] [--repertoire NAME] [--option NAME=VALUE ...]"),
    ("book move riskier or clearly worse.  Give both bots of a game the same N.\n",
     "book move riskier or clearly worse.  Give both bots of a game the same N.\n"
     "\n"
     "``--repertoire NAME`` opens with a prepared set-up (``REPERTOIRES``) where the bot's\n"
     "colour has one: until it is built or eight moves have passed, the set-up's next move is\n"
     "played unless the search finds it riskier or more than ``SETUP_MARGIN`` worse, or it\n"
     "puts a piece where a pawn in view takes it.  It comes before ``--book`` and\n"
     "``--variety``, which still apply to a move the set-up leaves to the search.\n"),
    ("BOOK_MARGIN = 0.3\n",
     "BOOK_MARGIN = 0.3\n"
     "SETUP_MOVES = 8  # own moves: a set-up still unfinished after that many is dropped\n"
     "# A set-up move may stand this far below the search's choice.  The search rates taking back on d5 with the\n"
     "# queen up to 0.23 above taking back with the pawn, which is what a set-up is there to overrule; a knight\n"
     "# given for a pawn costs 0.29.\n"
     "SETUP_MARGIN = 0.25\n"),
    ('BELIEF_OPTION = "belief_particles"  # the player\'s max_particles, for bots configured by options alone\n',
     'BELIEF_OPTION = "belief_particles"  # the player\'s max_particles, for bots configured by options alone\n'
     "\n\n"
     "@dataclass(frozen=True)\n"
     "class Setup:\n"
     '    """An opening set-up of one colour: ``moves`` in order, each the first move of its man; ``captures``\n'
     '    are pawn captures played before the next of them whenever they are moves."""\n'
     "\n"
     "    moves: tuple[str, ...]\n"
     "    captures: tuple[str, ...] = ()\n"
     "\n\n"
     "# Set-ups for --repertoire, by name and colour; a colour without one opens as the search likes.\n"
     '# "slav": on the ladder (v10, 571 games as Black, always 1...d5) the queen left home three times in the first\n'
     "# eight moves of every fifth game, which scored 37% where 56% was expected, and taking back on d5 with it\n"
     "# after 1.e4 scored 13 points under expectation.  Among teams rated 1700+ this set-up (bishop out before\n"
     "# ...e6, a pawn takes back on d5) is Black's best-scoring one.  runs/analysis/target2000-2026-11-28.\n"
     "REPERTOIRES: dict[str, dict[chess.Color, Setup]] = {\n"
     '    "slav": {chess.BLACK: Setup(("c7c6", "d7d5", "c8f5", "e7e6", "b8d7", "g8f6"),\n'
     '                                captures=("c6d5", "e6d5", "d5e4"))},\n'
     "}\n"
     "HOME = {square: piece.symbol() for square, piece in chess.Board().piece_map().items()}  # who starts where\n"),
    ("        opponent_net: tuple | None = None,\n    ) -> None:\n        self.side = side\n",
     "        opponent_net: tuple | None = None,\n        repertoire: str | None = None,\n    ) -> None:\n"
     "        self.side = side\n"),
    ("        self.book = book_line(book, side) if book is not None else []\n",
     "        self.book = book_line(book, side) if book is not None else []\n"
     "        self.setup: Setup | None = REPERTOIRES.get(repertoire, {}).get(side) if repertoire is not None else None\n"
     "        self.setup_move: str | None = None  # this turn's move, when it is the set-up's\n"),
    ("        self.engine: SearchEngine | None = None\n",
     "        self.engine: SearchEngine | None = None\n"
     "        if repertoire is not None and repertoire not in REPERTOIRES:  # the search's own openings still play\n"
     '            self._problem(f"repertoire {repertoire!r} is not one of {sorted(REPERTOIRES)}")\n'),
    ("        if self.engine is not None and (variety > 0 or self.book):\n",
     "        if self.engine is not None and (variety > 0 or self.book or self.setup is not None):\n"),
    ("        move, stats = None, {}\n", "        move, stats, self.setup_move = None, {}, None\n"),
    ("                booked = self._from_book(uci) if self.moves < len(self.book) else uci\n"
     "                uci = self._vary(uci) if booked == uci and self.moves < self.variety else booked\n",
     "                self.setup_move = self._from_setup(uci)\n"
     "                if self.setup_move is not None:\n"
     "                    uci = self.setup_move\n"
     "                else:\n"
     "                    booked = self._from_book(uci) if self.moves < len(self.book) else uci\n"
     "                    uci = self._vary(uci) if booked == uci and self.moves < self.variety else booked\n"),
    ("            move = self._fallback(legal)\n", "            move, self.setup_move = self._fallback(legal), None\n"),
    ('        if (wanted is None or not wanted.get("f", 1) or wanted["l"] > best["l"]\n'
     "                or self._score(wanted) < self._score(best) - BOOK_MARGIN):\n"
     "            return chosen\n"
     '        return wanted["m"]\n',
     '        return wanted["m"] if wanted is not None and self._worth_playing(wanted, best) else chosen\n'
     "\n"
     "    def _worth_playing(self, wanted: dict, best: dict, margin: float = BOOK_MARGIN) -> bool:\n"
     '        """Whether a prepared move may replace the search\'s choice: searched to the end, no riskier, near in value."""\n'
     '        return (bool(wanted.get("f", 1)) and wanted["l"] <= best["l"]\n'
     "                and self._score(wanted) >= self._score(best) - margin)\n"
     "\n"
     "    def _into_a_pawn(self, uci: str, view: str) -> bool:\n"
     '        """Whether a piece (not a pawn) would land on a square that an enemy pawn in view attacks."""\n'
     "        move = chess.Move.from_uci(uci)\n"
     '        pawn = "P" if self.side == chess.BLACK else "p"\n'
     "        covered_from = chess.SquareSet(chess.BB_PAWN_ATTACKS[self.side][move.to_square])\n"
     '        return view[move.from_square].lower() != "p" and any(view[square] == pawn for square in covered_from)\n'
     "\n"
     "    def _from_setup(self, chosen: str) -> str | None:\n"
     '        """The set-up\'s move for this turn; None once it is over, or when no move of it is to be played now.\n'
     "\n"
     "        The candidates are the set-up's captures that one of our pawns can make, then the first of its\n"
     "        moves whose man still stands at home; a later one never jumps the queue (the bishop goes out\n"
     "        before ...e6).  A candidate is not played when the search finds it riskier or more than\n"
     "        SETUP_MARGIN worse than its own choice, or when it puts a piece where a pawn in view takes it.\n"
     '        """\n'
     '        view = self.tracker.current or ""\n'
     "        if self.setup is None or self.moves >= SETUP_MOVES or len(view) != 64:\n"
     "            return None\n"
     "        try:\n"
     '            pawn = "p" if self.side == chess.BLACK else "P"\n'
     "            captures = [uci for uci in self.setup.captures if view[chess.parse_square(uci[:2])] == pawn]\n"
     "            at_home = [uci for uci in self.setup.moves\n"
     "                       if view[chess.parse_square(uci[:2])] == HOME.get(chess.parse_square(uci[:2]))]\n"
     '            table = {entry["m"]: entry for entry in self.engine.last_decision()["top"]}\n'
     "            best = table[chosen]\n"
     "            for uci in (*captures, *at_home[:1]):\n"
     "                wanted = table.get(uci)\n"
     "                if (wanted is not None and self._worth_playing(wanted, best, SETUP_MARGIN)\n"
     "                        and not self._into_a_pawn(uci, view)):\n"
     "                    return uci\n"
     "        except Exception as error:  # noqa: BLE001 - the search's choice still plays\n"
     '            self._problem(f"set-up: {error!r}")\n'
     "        return None\n"),
    ("        line.update(n=self.moves, sent=move.uci(), clock=round(clock, 2), budget=round(budget, 3),\n",
     "        if self.setup is not None and self.moves <= SETUP_MOVES:  # this move was the set-up's, or not (\"-\")\n"
     '            line["setup"] = self.setup_move or "-"\n'
     "        line.update(n=self.moves, sent=move.uci(), clock=round(clock, 2), budget=round(budget, 3),\n"),
    ('    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see book_line)")\n',
     '    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see book_line)")\n'
     '    parser.add_argument("--repertoire", choices=sorted(REPERTOIRES), default=None,\n'
     '                        help="open with this set-up where the colour has one (see REPERTOIRES)")\n'),
    ("            opponent_net=opponent_net,\n        )\n    )\n",
     "            opponent_net=opponent_net,\n            repertoire=args.repertoire,\n        )\n    )\n"),
]
HYBRID_EDITS = [
    ("from sprint.bot.search_bot import (DEFAULT_MAX_PARTICLES, DEFAULT_THREADS, SearchPlayer, _option,\n",
     "from sprint.bot.search_bot import (DEFAULT_MAX_PARTICLES, DEFAULT_THREADS, REPERTOIRES, SearchPlayer, _option,\n"),
    ("        opponent_net: tuple | None = None,\n    ) -> None:\n"
     "        super().__init__(side, seed, max_particles, threads, budget_scale, options, log, variety, eval_weights, book,\n"
     "                         opponent_net)\n",
     "        opponent_net: tuple | None = None,\n        repertoire: str | None = None,\n    ) -> None:\n"
     "        super().__init__(side, seed, max_particles, threads, budget_scale, options, log, variety, eval_weights, book,\n"
     "                         opponent_net, repertoire)\n"),
    ('    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see search_bot)")\n',
     '    parser.add_argument("--book", type=int, default=None, help="test matches: open with line N (see search_bot)")\n'
     '    parser.add_argument("--repertoire", choices=sorted(REPERTOIRES), default=None,\n'
     '                        help="open with this set-up where the colour has one (see search_bot)")\n'),
    ("            variety=args.variety, eval_weights=eval_weights, book=args.book, opponent_net=opponent_net,\n        )\n",
     "            variety=args.variety, eval_weights=eval_weights, book=args.book, opponent_net=opponent_net,\n"
     "            repertoire=args.repertoire,\n        )\n"),
]
RUN_EDITS = [("    --variety 6 --option ", "    --variety 6 --repertoire slav --option ")]
# Lines of the edits that the working tree words differently because it has grown since the live package
# (more constructor arguments); every other added line must stand in the tree as it is here.
TREE_DIFFERS = ("opponent_net: tuple | None = None,", "opponent_net=opponent_net,", "opponent_net, repertoire)",
                "variety=args.variety, eval_weights=eval_weights")


def patched(name: str, text: str, edits: list[tuple[str, str]], tree: str | None) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected once, found {text.count(old)} times: {old[:70]!r}")
        text = text.replace(old, new)
        for line in new.splitlines():
            added = line not in old.splitlines()
            if tree is not None and added and line.strip() and line not in tree and not any(k in line for k in TREE_DIFFERS):
                raise SystemExit(f"{name}: not in the working tree: {line!r}")
    compile(text, name, "exec") if name.endswith(".py") else None
    return text


def main() -> int:
    out = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else ROOT / "dist" / "hybrid-v11a-v3net-eval4-oppa-slav.zip"
    edits = {SEARCH_BOT: SEARCH_EDITS, HYBRID_BOT: HYBRID_EDITS, RUN: RUN_EDITS}
    changed = []
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out, "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename in edits:
                tree = (TREE / info.filename).read_text() if info.filename != RUN else None
                data = patched(info.filename, data.decode(), edits[info.filename], tree).encode()
                changed.append(info.filename)
            target.writestr(info, data, compress_type=info.compress_type)
    if sorted(changed) != sorted(edits):
        raise SystemExit(f"entries changed {changed}, expected {sorted(edits)}")
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out) as target:
        same = [name for name in source.namelist() if name not in edits and source.read(name) == target.read(name)]
        if source.namelist() != target.namelist() or len(same) != len(source.namelist()) - len(edits):
            raise SystemExit("an entry that should be untouched differs")
        print(target.read(RUN).decode().splitlines()[-2][:120] + " ...")
    print(f"{out}: {out.stat().st_size} bytes, {len(same)} entries byte for byte as live, changed {changed}")
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
