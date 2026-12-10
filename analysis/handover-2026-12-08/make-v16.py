#!/usr/bin/env python3
"""Build the v16 candidate: the live v15 ZIP with a larger prepared table and nothing else.

    make-v16.py TABLE.json [OUT.zip]      (TABLE.json from build_prepared.py)

v15 (the other session's, live since 2026-12-08 18:38 UTC) reads sprint/bot/prepared.json: key of our turn ->
{"move": ...} and / or the true positions.  v16 adds entries for White only: the first move 1.d4 and the line
that beats Knight Vision v37 as Black (build_prepared.py).  No code changes: every entry of the package but the
table is copied byte for byte, every entry of v15's table is kept as it is.  Nothing is uploaded here.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v15a-v3net-eval4-oppa-triangle-sf16-queen-knight-prepared.zip"
LIVE_SHA = "83d1327709abbb1261fd02ed74b0df064f3f694f30a244108b7b120fb1f1e6fa"
NAME = "hybrid-v16e-v3net-eval4-oppa-triangle-sf16-queen-knight-prepared-d4.zip"
PREPARED = "sprint/bot/prepared.json"
SQUARES = {file + rank for file in "abcdefgh" for rank in "12345678"}


def checked(path: Path, old: dict) -> bytes:
    """The new table's bytes: every old entry unchanged, every new one a move for a key of 32 hex digits."""
    table = json.loads(path.read_text())
    if not isinstance(table, dict):
        raise SystemExit(f"{path}: not a table")
    for key, entry in old.items():
        if table.get(key) != entry:
            raise SystemExit(f"{path}: the live entry {key} is gone or changed")
    for key, entry in table.items():
        if key in old:
            continue
        move = entry.get("move") if isinstance(entry, dict) else None
        if not (len(key) == 32 and all(digit in "0123456789abcdef" for digit in key) and set(entry) == {"move"}
                and isinstance(move, str) and move[:2] in SQUARES and move[2:4] in SQUARES and move[4:] in ("", "q")):
            raise SystemExit(f"{path}: not a move entry: {key!r}: {entry!r}")
    if len(table) == len(old):
        raise SystemExit(f"{path}: nothing new")
    return path.read_bytes()


def main() -> int:
    if not 2 <= len(sys.argv) <= 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[2]).expanduser() if len(sys.argv) == 3 else ROOT / "dist" / NAME
    if out.exists():
        raise SystemExit(f"{out} is there already: name another output")
    if hashlib.sha256(LIVE.read_bytes()).hexdigest() != LIVE_SHA:
        raise SystemExit(f"{LIVE} is not the live v15 package")
    part = out.with_name(out.name + ".part")  # the name appears only once every check has passed
    with zipfile.ZipFile(LIVE) as source:
        old = json.loads(source.read(PREPARED))
        table = checked(Path(sys.argv[1]).expanduser(), old)
        with zipfile.ZipFile(part, "w") as target:
            for info in source.infolist():
                data = table if info.filename == PREPARED else source.read(info.filename)
                target.writestr(copy.copy(info), data)  # a copy: writing moves the entry's offset
        with zipfile.ZipFile(part) as made:
            if made.namelist() != source.namelist() or made.testzip() is not None:
                raise SystemExit("the new package does not read back")
            other = [info.filename for info in source.infolist()
                     if info.filename != PREPARED and (made.read(info.filename) != source.read(info.filename)
                                                       or made.getinfo(info.filename).external_attr != info.external_attr)]
            if other or made.read(PREPARED) != table:
                raise SystemExit(f"the package differs from v15 beyond the table: {other}")
    part.replace(out)
    print(f"{out}  {out.stat().st_size} bytes  sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
    print(f"{PREPARED}: {len(old)} entries as in v15, {len(json.loads(table)) - len(old)} new; {len(source.namelist()) - 1} other entries byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
