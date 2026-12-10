#!/usr/bin/env python3
"""Build the v17 candidate: a live package (v16e, or v15a) that knows Knight Vision by the time its first move took.

    make-v17.py patch BASE.zip DIR        unpack BASE.zip into the new folder DIR with the bot file patched
    make-v17.py zip BASE.zip DIR OUT.zip  the package: BASE's entries byte for byte, DIR's bot file and DIR's table

Between the two steps `prepare_e5.py` writes DIR/sprint/bot/prepared.json (BASE's table plus the new entries).

Why (README here, section of 12-09): as White, Knight Vision v37 loses one and the same 87-ply game to
1.d4 e5 2.dxe5 d6 3.Nf3 Nc6 4.exd6 Bxd6 5.e4 … (duck: 13 wins of 13, its replies the same every time).  As Black
we cannot see who the opponent is before our first move, and 1...e5 against everyone would give a pawn in half
of our Black games.  But the arena freezes us while the other side moves, and Knight Vision takes 0.18–0.44 s
for its first move where most teams take milliseconds or seconds.  The bot now measures how long it sat idle
between the end of its start-up and its first turn (wall time less its own processor time: as Black that is the
other side's first move plus the arena's switching), logs it at move 1 (``"wait"``), and a table entry may
carry ``"wait": [low, high]``: it applies only inside that window.  Nothing is uploaded here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

BASES = {  # sha256 of the packages this may be built on -> what they are
    "f6b646f12aed689871f2c6afdb8bdbe27ea9c6974d92a5ca337ed08c25216654": "v16e (arena v16)",
    "83d1327709abbb1261fd02ed74b0df064f3f694f30a244108b7b120fb1f1e6fa": "v15a (arena v15)",
}
SEARCH_BOT = "sprint/bot/search_bot.py"
PREPARED = "sprint/bot/prepared.json"

EDITS = [
    # the end of start-up: from here to the first turn the bot only waits
    ("        if engine_path is not None:\n            self.adviser = self._start_adviser(engine_path)\n",
     "        if engine_path is not None:\n            self.adviser = self._start_adviser(engine_path)\n"
     "        self.waited: float | None = None  # seconds idle before our first turn; as Black, the other side's first move\n"
     "        self._idle_from = (time.monotonic(), time.process_time())  # start-up is over\n"),
    ("    def choose(self, clock: float) -> chess.Move:\n        started = time.perf_counter()\n",
     "    def choose(self, clock: float) -> chess.Move:\n"
     "        if self.waited is None:  # our first turn: wall time since start-up less our own processor time\n"
     "            self.waited = max(0.0, time.monotonic() - self._idle_from[0] - (time.process_time() - self._idle_from[1]))\n"
     "        started = time.perf_counter()\n"),
    ("            if entry is None:\n                return None\n            self.prep = {}\n",
     "            if entry is None:\n                return None\n"
     "            window = entry.get(\"wait\")  # an entry for an opponent known by the time its first move took\n"
     "            if window is not None and not (self.waited is not None and window[0] <= self.waited <= window[1]):\n"
     "                return None\n"
     "            self.prep = {}\n"),
    ("        if self.turn_key is not None and self.moves <= KEY_MOVES:\n            line[\"key\"] = self.turn_key.hex()[:8]\n",
     "        if self.turn_key is not None and self.moves <= KEY_MOVES:\n            line[\"key\"] = self.turn_key.hex()[:8]\n"
     "        if self.moves == 1 and self.waited is not None:\n            line[\"wait\"] = round(self.waited, 3)\n"),
]


def patched(text: str) -> str:
    for old, new in EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"anchor occurs {text.count(old)} times, not once: {old!r}")
        text = text.replace(old, new)
    return text


def base(path: Path) -> zipfile.ZipFile:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in BASES:
        raise SystemExit(f"{path} is not one of the packages this is built on: {sorted(BASES.values())}")
    print(f"base: {BASES[digest]}")
    return zipfile.ZipFile(path)


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "patch":
        out = Path(sys.argv[3])
        if out.exists():
            raise SystemExit(f"{out} exists")
        with base(Path(sys.argv[2]).expanduser()) as source:
            source.extractall(out)
            (out / SEARCH_BOT).write_text(patched(source.read(SEARCH_BOT).decode()))
        for item in out.rglob("*.sh"):
            item.chmod(0o755)
        print(f"{out}: the base with {len(EDITS)} edits in {SEARCH_BOT}")
        return 0
    if len(sys.argv) == 5 and sys.argv[1] == "zip":
        folder, out = Path(sys.argv[3]), Path(sys.argv[4]).expanduser()
        if out.exists():
            raise SystemExit(f"{out} exists")
        with base(Path(sys.argv[2]).expanduser()) as source:
            bot = patched(source.read(SEARCH_BOT).decode())
            if (folder / SEARCH_BOT).read_text() != bot:
                raise SystemExit(f"{folder / SEARCH_BOT} is not the patched base file")
            old, table = json.loads(source.read(PREPARED)), (folder / PREPARED).read_bytes()
            new = json.loads(table)
            changed = [key for key, entry in old.items() if new.get(key) != entry]
            if changed or len(new) <= len(old):
                raise SystemExit(f"the table must keep every entry of the base and add some: changed {changed[:3]}")
            part = out.with_name(out.name + ".part")  # the name appears only once every check has passed
            with zipfile.ZipFile(part, "w") as target:
                for info in source.infolist():
                    data = {SEARCH_BOT: bot.encode(), PREPARED: table}.get(info.filename)
                    target.writestr(copy.copy(info), source.read(info.filename) if data is None else data)
            with zipfile.ZipFile(part) as made:
                other = [info.filename for info in source.infolist() if info.filename not in (SEARCH_BOT, PREPARED)
                         and (made.read(info.filename) != source.read(info.filename)
                              or made.getinfo(info.filename).external_attr != info.external_attr)]
                names = made.namelist() == source.namelist()
                bad = made.testzip()
            if other or not names or bad:
                part.unlink()
                raise SystemExit(f"package differs from the base beyond the bot file and the table: {other} {names} {bad}")
            part.rename(out)
        print(f"{out}  {out.stat().st_size} bytes  sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}"
              f"  table {len(old)} -> {len(new)} entries")
        return 0
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
