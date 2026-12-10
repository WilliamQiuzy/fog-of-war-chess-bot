#!/usr/bin/env python3
"""Build the v15 candidate package: the live v14 ZIP with prepared lines and one rule against repetition.

    make-v15.py LINES.json [OUT.zip]     the package (LINES.json from build_lines.py)
    make-v15.py --source                 the patched sprint/bot/search_bot.py on stdout (for tests in a scratch copy)

1. Prepared lines (``lines.json`` at the package's root, ``SearchPlayer._line``): the move to play, by the
   history of our own views at our turns.  A history that is not in the table leaves the move to the search as
   before, so against everybody else the bot is v14 from the first unknown view on.  What is in it and why:
   build_lines.py.  A line's move plays whatever the search says; the search still runs (LINE_SECONDS) so the
   log line and the player's state are the usual ones.  Log field "line".
2. No repetition when ahead (``fresher_move``, ``SearchPlayer._fresher``): with our material AHEAD_MATERIAL or
   more in front, a move that brings back an earlier placement of our own men gives way to the search's best
   move that repeats less, if that is no likelier to lose the king, searched to the end and within
   REPEAT_MARGINS of it.  Captures stand.  Why: 13 of v12-v14's 40 draws came with us two pawns or more ahead
   (+6 against a 1560 team among them), the king or a rook going to and fro.  Log field "repeat".

As make-v14.py: text edits whose anchors must each occur exactly once in the package's bot file; every other
entry is copied byte for byte.  The shared working tree is not touched (its search_bot.py is another version).
Nothing is uploaded here.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v14b-v3net-eval4-oppa-triangle-sf16-queen-knight.zip"
NAME = "hybrid-v15a-v3net-eval4-oppa-triangle-sf16-queen-knight-lines.zip"
SEARCH_BOT = "sprint/bot/search_bot.py"
LINES = "lines.json"

IMPORTS = "import argparse\nimport json\n"
KNIGHT = "KNIGHT_MARGIN = 0.15\n"
OVERRULE = "def overrule(chosen: str, candidates: Sequence[str], values: Mapping[str, float], veto: float) -> tuple[str, float]:\n"
INIT = "        self._prior_bonus = self._repetition_penalty = 0.0\n"
LEGAL = "        legal = self.tracker.legal_moves()\n        self._update_belief(clock)\n"
BUDGET = "        search_budget = budget * (1.0 - self.adviser_plan.share) if advised else budget\n"
RESET = "        self.deferred = None\n        if self.engine is not None:\n"
KNIGHT_FIRST = "                if self.setup_move is None:\n                    uci = self._knight_first(uci, searched)\n"
NOT_LEGAL = "        if move not in legal:\n            if move is not None:\n"
CANDIDATES = "    def _candidates(self, top: list[dict], chosen: str) -> list[str]:\n"  # the new methods go before it
DEFERRED = ("        if self.deferred is not None:  # a knight went before this pawn move\n"
            '            line["deferred"] = self.deferred\n')

SEARCH_EDITS = [
    (IMPORTS, "import argparse\nimport hashlib\nimport json\n"),
    (KNIGHT,
     KNIGHT
     + "# Prepared lines: the move to play by the history of our own views at our turns (LINES_FILE at the package's\n"
     "# root: the first LINE_KEY_LENGTH hex digits of the SHA-1 of those views, one after the other -> the move).\n"
     "# Against an opponent that repeats itself the same views come back, and so does the game; a history that is\n"
     "# not in the table leaves the move to the search.\n"
     'LINES_FILE = "lines.json"\n'
     "LINE_KEY_LENGTH = 20\n"
     "LINE_SECONDS = 0.5  # the search before a prepared move: for the log line, not for the move\n"
     "# With our material this far in front (centipawns, in the heaviest particle) a move that brings back an\n"
     "# earlier placement of our own men gives way to the search's best that repeats less, if that stands no more\n"
     "# than this below it in search value: half a pawn against a second occurrence, a pawn against a third.\n"
     "# Thirteen of 40 ladder draws (v12-v14) came two pawns or more ahead, the king or a rook going to and fro.\n"
     "AHEAD_MATERIAL = 200\n"
     "REPEAT_MARGINS = (0.08, 0.16)\n"),
    (OVERRULE,
     "def load_lines(path: Path) -> dict[str, str]:\n"
     '    """The prepared lines from ``path`` (key -> move in UCI); none without a readable table."""\n'
     "    try:\n"
     "        table = json.loads(path.read_text())\n"
     "    except FileNotFoundError:\n"
     "        return {}\n"
     "    except (OSError, ValueError) as error:  # a bad file must not forfeit the game\n"
     '        sys.stderr.write(f"[search_bot] could not load the prepared lines ({error!r}); playing without them\\n")\n'
     "        return {}\n"
     "    if not isinstance(table, dict):\n"
     "        return {}\n"
     "    return {key: move for key, move in table.items() if isinstance(key, str) and isinstance(move, str)}\n"
     "\n"
     "\n"
     "def fresher_move(chosen: str, top: Sequence[Mapping], material: float, score, capture: bool = False,\n"
     "                 ahead: float = AHEAD_MATERIAL, margins: Sequence[float] = REPEAT_MARGINS) -> str:\n"
     '    """The move to play instead of ``chosen`` so as not to repeat ourselves while ahead, or ``chosen`` itself.\n'
     "\n"
     "    ``top`` is the search's table (\"r\": earlier occurrences of our own placement after the move), ``score``\n"
     "    what it maximised.  Only with ``material`` at least ``ahead`` and ``chosen`` no ``capture``; the\n"
     "    replacement repeats less, was searched to the end, is no likelier to lose the king and stands at most\n"
     "    the margin for ``chosen``'s count below it.\n"
     '    """\n'
     '    table = {entry["m"]: entry for entry in top}\n'
     "    mine = table.get(chosen)\n"
     '    if capture or material < ahead or mine is None or mine.get("r", 0) < 1:\n'
     "        return chosen\n"
     '    margin = margins[min(int(mine["r"]), len(margins)) - 1]\n'
     '    fresher = [entry for entry in top if entry.get("f", 1) and entry["l"] <= mine["l"]\n'
     '               and entry.get("r", 0) < mine["r"] and score(entry) >= score(mine) - margin]\n'
     '    return max(fresher, key=score)["m"] if fresher else chosen\n'
     "\n"
     "\n"
     + OVERRULE),
    (INIT,
     "        self.lines = load_lines(Path(__file__).resolve().parents[2] / LINES_FILE)\n"
     "        self._seen = hashlib.sha1()  # our views at our turns so far: the key into the lines\n"
     "        self.line_move: str | None = None  # this turn's move, when a prepared line gave it\n"
     "        self.repeat: str | None = None  # the repeating move that this turn's move replaced\n"
     + INIT),
    (LEGAL,
     "        legal = self.tracker.legal_moves()\n"
     "        line = self._line(legal)\n"
     "        self._update_belief(clock)\n"),
    (BUDGET,
     BUDGET
     + "        if line is not None:  # the prepared move plays whatever the search finds\n"
     "            advised, search_budget = False, min(search_budget, LINE_SECONDS)\n"),
    (RESET,
     "        self.deferred = None\n        self.repeat = None\n        if self.engine is not None:\n"),
    (KNIGHT_FIRST,
     KNIGHT_FIRST
     + "                    uci = self._fresher(uci)\n"),
    (NOT_LEGAL,
     "        if line is not None:\n"
     "            move, self.setup_move, self.advice, self.deferred, self.repeat = line, None, None, None, None\n"
     + NOT_LEGAL),
    (CANDIDATES,
     "    def _line(self, legal: list[chess.Move]) -> chess.Move | None:\n"
     '        """The prepared move for this turn, when the history of our views is one the lines know (``LINES_FILE``)."""\n'
     "        self.line_move = None\n"
     "        try:\n"
     '            self._seen.update((self.tracker.current or "").encode())\n'
     "            uci = self.lines.get(self._seen.hexdigest()[:LINE_KEY_LENGTH])\n"
     "            if uci is None:\n"
     "                return None\n"
     "            move = chess.Move.from_uci(uci)\n"
     "            if move in legal:\n"
     "                self.line_move = uci\n"
     "                return move\n"
     '            self._problem(f"line: {uci} is not legal here")\n'
     "        except Exception as error:  # noqa: BLE001 - the search's move plays\n"
     '            self._problem(f"line: {error!r}")\n'
     "        return None\n"
     "\n"
     "    def _fresher(self, uci: str) -> str:\n"
     '        """Ahead in material: the move to play instead of ``uci`` when that repeats our placement (``fresher_move``)."""\n'
     "        try:\n"
     "            decision = self.engine.last_decision()\n"
     '            view = self.tracker.current or ""\n'
     "            target = view[chess.parse_square(uci[2:4])] if len(view) == 64 else \"-\"\n"
     '            played = fresher_move(uci, decision["top"], decision.get("material", 0), self._score,\n'
     "                                  capture=target.isalpha())\n"
     "            if played != uci:\n"
     "                self.repeat = uci\n"
     "            return played\n"
     "        except Exception as error:  # noqa: BLE001 - the move stands\n"
     '            self._problem(f"repetition: {error!r}")\n'
     "            return uci\n"
     "\n"
     + CANDIDATES),
    (DEFERRED,
     DEFERRED
     + "        if self.line_move is not None:  # a prepared line's move\n"
     '            line["line"] = self.line_move\n'
     "        if self.repeat is not None:  # ahead: this move would have repeated our placement\n"
     '            line["repeat"] = self.repeat\n'),
]


def patched(name: str, text: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected once, found {text.count(old)} times: {old[:70]!r}")
        text = text.replace(old, new)
    compile(text, name, "exec")
    return text


def checked_lines(path: Path) -> bytes:
    """The table's bytes, after a look at every row: a 20-digit key and a move in UCI."""
    table = json.loads(path.read_text())
    if not isinstance(table, dict) or not table:
        raise SystemExit(f"{path}: not a table of lines")
    for key, move in table.items():
        if not (isinstance(key, str) and len(key) == 20 and all(digit in "0123456789abcdef" for digit in key)):
            raise SystemExit(f"{path}: not a key: {key!r}")
        if not (isinstance(move, str) and len(move) in (4, 5) and move[0] in "abcdefgh" and move[2] in "abcdefgh"
                and move[1] in "12345678" and move[3] in "12345678" and move[4:] in ("", "q", "r", "b", "n")):
            raise SystemExit(f"{path}: not a move: {move!r}")
    return path.read_bytes()


def main() -> int:
    arguments = sys.argv[1:]
    if arguments == ["--source"]:
        with zipfile.ZipFile(LIVE) as source:
            sys.stdout.write(patched(SEARCH_BOT, source.read(SEARCH_BOT).decode(), SEARCH_EDITS))
        return 0
    if not 1 <= len(arguments) <= 2:
        raise SystemExit(__doc__)
    lines = checked_lines(Path(arguments[0]).expanduser())
    out = Path(arguments[1]).expanduser() if len(arguments) == 2 else ROOT / "dist" / NAME
    if out.exists():
        raise SystemExit(f"{out} is there already: name another output")
    if out.resolve() == LIVE.resolve():
        raise SystemExit("the output is the live package")
    changed = []
    final, out = out, out.with_name(out.name + ".part")  # the name appears only once every check has passed
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out, "w") as target:
        if LINES in source.namelist():
            raise SystemExit(f"the live package already has {LINES}")
        for info in source.infolist():
            data = source.read(info)
            if info.filename == SEARCH_BOT:
                data = patched(info.filename, data.decode(), SEARCH_EDITS).encode()
                changed.append(info.filename)
            target.writestr(info, data, compress_type=info.compress_type)
        model = source.getinfo("eval.json")  # a data file at the root: the new one gets its mode and date
        entry = zipfile.ZipInfo(LINES, date_time=model.date_time)
        entry.external_attr, entry.compress_type = model.external_attr, zipfile.ZIP_DEFLATED
        target.writestr(entry, lines)
    if changed != [SEARCH_BOT]:
        raise SystemExit(f"entries changed {changed}, expected {[SEARCH_BOT]}")
    with zipfile.ZipFile(LIVE) as source, zipfile.ZipFile(out) as target:
        same = [name for name in source.namelist() if name != SEARCH_BOT and source.read(name) == target.read(name)]
        if [*source.namelist(), LINES] != target.namelist() or len(same) != len(source.namelist()) - 1:
            raise SystemExit("an entry that should be untouched differs")
        if target.read(LINES) != lines or target.testzip() is not None:
            raise SystemExit("the new package does not read back")
    out.replace(final)
    print(f"{final}  {final.stat().st_size} bytes  sha256 {hashlib.sha256(final.read_bytes()).hexdigest()}")
    print(f"copied byte for byte: {len(same)} entries; changed: {changed}; added: {LINES} ({len(json.loads(lines))} states)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
