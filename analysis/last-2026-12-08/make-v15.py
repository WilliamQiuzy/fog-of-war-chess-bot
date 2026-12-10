#!/usr/bin/env python3
"""Build the v15 candidate: the live v14 ZIP plus prepared knowledge of lines one opponent repeats.

    make-v15.py patch DIR        unpack the live v14 ZIP into the new folder DIR with the bot file patched
    make-v15.py zip DIR OUT.zip  the package: v14's entries byte for byte, DIR's bot file and DIR's prepared.json

Between the two steps `prepare_kv.py` writes DIR/sprint/bot/prepared.json with the patched bot's own key
functions.  Why (README here): Knight Vision v37 samples its first ten moves and is exactly repeatable after
ply 20; it has beaten us 15 times of 16, as White with one and the same game.  The bot keeps a hash of what it
has seen at its turns and what it has played (``trail``).  Where that hash is in the prepared table, the entry
names a move to play (``move``), the true positions to continue from (``fens`` with ``weights``: the belief is
reset to them, the engine's own ``reset``), or both.  An entry applies only when our whole history is the stored game's, so no
other game changes.  Any trouble leaves the move to the usual path (problem line).  Nothing is uploaded here.
"""
from __future__ import annotations

import copy
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v14b-v3net-eval4-oppa-triangle-sf16-queen-knight.zip"
LIVE_SHA = "2eb7b2f846c00302e79dd6e08cd695ad189ea2dfe3df5274e18da7a7b72e9417"
SEARCH_BOT = "sprint/bot/search_bot.py"
PREPARED = "sprint/bot/prepared.json"

FUNCTIONS = '''

# Prepared knowledge of lines one opponent repeats (2026-12-08).  Knight Vision v37 samples its first ten moves
# and is exactly repeatable after ply 20; as White it has played one and the same game against our set-up.  The
# trail is a hash of the views our moves were chosen on and of the moves we played; where the table holds it, the
# entry names the move to play, the true position to continue from, or both.  Only a game that is the stored one
# from our seat, move for move, reaches an entry.
PREPARED_FILE = Path(__file__).with_name("prepared.json")
KEY_MOVES = 24  # own moves whose key is logged, to check the table against a ladder game


def trail_start(side: chess.Color) -> bytes:
    return b"white" if side == chess.WHITE else b"black"


def trail_at(trail: bytes, view: str) -> bytes:
    """The key of a turn: all our turns before it and the view this move is chosen on."""
    return hashlib.blake2b(trail + b"|" + view.encode(), digest_size=16).digest()


def trail_after(key: bytes, uci: str) -> bytes:
    """The trail once ``uci`` was played at the turn with ``key``."""
    return hashlib.blake2b(key + b">" + uci.encode(), digest_size=16).digest()


def load_prepared(path: Path) -> dict[str, dict]:
    """key (hex) -> {"move": uci, "fens": positions, "weights": theirs}; empty when the file is absent or not what it should be."""
    try:
        table = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(table, dict):
        return {}
    return {key: entry for key, entry in table.items() if isinstance(entry, dict)}
'''

METHOD = '''    def _prepared(self) -> dict | None:
        """This turn's prepared entry, the belief already continued from its position if it names one."""
        self.prep, self.turn_key = None, None
        try:
            self.turn_key = trail_at(self.trail, self.tracker.current or "")
            entry = self.prepared.get(self.turn_key.hex())
            if entry is None:
                return None
            self.prep = {}
            fens = entry.get("fens")
            if isinstance(fens, list) and fens and self.engine is not None:
                self.engine.reset(fens, entry.get("weights"))
                self.prep["known"] = len(fens)
            return entry
        except Exception as error:  # noqa: BLE001 - the turn goes on without it
            self._problem(f"prepared: {error!r}")
            return None

'''

EDITS = [
    ("import argparse\n", "import argparse\nimport hashlib\n"),
    ("KNIGHT_MARGIN = 0.15\n", "KNIGHT_MARGIN = 0.15\n" + FUNCTIONS),
    ("        self.deferred: str | None = None  # this turn's pawn move, when a knight went before it\n",
     "        self.deferred: str | None = None  # this turn's pawn move, when a knight went before it\n"
     "        self.prepared = load_prepared(PREPARED_FILE)\n"
     "        self.trail = trail_start(side)  # our turns so far: the views they were chosen on and the moves\n"
     "        self.turn_key: bytes | None = None  # this turn's key\n"
     "        self.prep: dict | None = None  # this turn's prepared entry as logged, when there is one\n"),
    ("        self.deferred = None\n        if self.engine is not None:\n",
     "        self.deferred = None\n        entry = self._prepared()\n        if self.engine is not None:\n"),
    ("                    uci = self._knight_first(uci, searched)\n                move = chess.Move.from_uci(uci)\n",
     "                    uci = self._knight_first(uci, searched)\n"
     "                wanted = entry.get(\"move\") if entry is not None else None\n"
     "                if isinstance(wanted, str) and chess.Move.from_uci(wanted) in legal:  # the prepared move plays\n"
     "                    uci, self.advice, self.deferred = wanted, None, None\n"
     "                    self.prep[\"move\"] = wanted\n"
     "                move = chess.Move.from_uci(uci)\n"),
    ("        self.moves += 1\n        self._report(move, clock, budget, stats)\n",
     "        self.moves += 1\n"
     "        if self.turn_key is not None:\n"
     "            self.trail = trail_after(self.turn_key, move.uci())\n"
     "        self._report(move, clock, budget, stats)\n"),
    ("        if self.deferred is not None:  # a knight went before this pawn move\n            line[\"deferred\"] = self.deferred\n",
     "        if self.deferred is not None:  # a knight went before this pawn move\n            line[\"deferred\"] = self.deferred\n"
     "        if self.prep is not None:  # a prepared entry applied\n            line[\"prep\"] = self.prep\n"
     "        if self.turn_key is not None and self.moves <= KEY_MOVES:\n            line[\"key\"] = self.turn_key.hex()[:8]\n"),
    ("    def record(self, move: chess.Move) -> None:\n", METHOD + "    def record(self, move: chess.Move) -> None:\n"),
]


def patched(text: str) -> str:
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"anchor occurs {text.count(old)} times, not once: {old!r}")
        text = text.replace(old, new)
    return text


def live() -> zipfile.ZipFile:
    if hashlib.sha256(LIVE.read_bytes()).hexdigest() != LIVE_SHA:
        raise SystemExit(f"{LIVE} is not the live v14 package")
    return zipfile.ZipFile(LIVE)


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "patch":
        out = Path(sys.argv[2])
        if out.exists():
            raise SystemExit(f"{out} exists")
        with live() as source:
            source.extractall(out)
            (out / SEARCH_BOT).write_text(patched(source.read(SEARCH_BOT).decode()))
        for item in out.rglob("*.sh"):
            item.chmod(0o755)
        print(f"{out}: v14 with {len(EDITS)} edits in {SEARCH_BOT}")
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "zip":
        folder, out = Path(sys.argv[2]), Path(sys.argv[3])
        if out.exists():
            raise SystemExit(f"{out} exists")
        with live() as source:
            bot = patched(source.read(SEARCH_BOT).decode())
            if (folder / SEARCH_BOT).read_text() != bot:
                raise SystemExit(f"{folder / SEARCH_BOT} is not the patched v14 file")
            table = (folder / PREPARED).read_bytes()
            with zipfile.ZipFile(out, "w") as target:
                for info in source.infolist():
                    data = bot.encode() if info.filename == SEARCH_BOT else source.read(info.filename)
                    target.writestr(copy.copy(info), data)  # a copy: writing moves the entry's offset
                entry = zipfile.ZipInfo(PREPARED, date_time=source.getinfo(SEARCH_BOT).date_time)
                entry.compress_type, entry.external_attr = zipfile.ZIP_DEFLATED, source.getinfo(SEARCH_BOT).external_attr
                target.writestr(entry, table)
            with zipfile.ZipFile(out) as made:
                other = [info.filename for info in source.infolist()
                         if info.filename != SEARCH_BOT and made.read(info.filename) != source.read(info.filename)]
                added = sorted(set(made.namelist()) - set(source.namelist()))
        if other or added != [PREPARED]:
            raise SystemExit(f"package differs from v14 beyond the bot file and the table: {other} {added}")
        print(f"{out}  {out.stat().st_size} bytes  sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
