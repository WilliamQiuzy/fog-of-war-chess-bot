#!/usr/bin/env python3
"""Build the v13 candidate package: the live v12 ZIP with Black's set-up changed from "slav" to "triangle" and nothing else.

    make-v13.py [OUT.zip]

As make-v11.py (target2000-2026-11-28): the live package's bot file is older than the working tree, so the new
set-up is carried over as a text edit to the package's own ``search_bot.py`` (the anchor must occur exactly
once there, and every inserted line must stand word for word in the working tree, where the tests run);
``run.sh`` names ``--repertoire triangle``; every other entry is copied byte for byte.  Nothing is uploaded here.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
LIVE = ROOT / "dist" / "hybrid-v12e-v3net-eval4-oppa-slav-sf16.zip"
TREE = ROOT / "repo"
SEARCH_BOT, RUN = "sprint/bot/search_bot.py", "run.sh"

SLAV = ('    "slav": {chess.BLACK: Setup(("c7c6", "d7d5", "c8f5", "e7e6", "b8d7", "g8f6"),\n'
        '                                captures=("c6d5", "e6d5", "d5e4"))},\n')
SEARCH_EDITS = [
    (SLAV + "}\n",
     SLAV
     + '    # "triangle": "slav" with the bishop left at home.  On f5 nothing of ours covers it, and by 12-05 teams\n'
     "    # kept a queen or bishop on d3 for it out of our sight: taken at once in 13 of v12's 150 games as Black,\n"
     "    # 1 point from them.  Here every piece lands on a covered square.  runs/analysis/train-2026-12-04.\n"
     '    "triangle": {chess.BLACK: Setup(("c7c6", "d7d5", "e7e6", "b8d7", "g8f6"),\n'
     '                                    captures=("c6d5", "e6d5", "d5e4"))},\n'
     "}\n"),
]
RUN_EDITS = [(" --repertoire slav ", " --repertoire triangle ")]


def patched(name: str, text: str, edits: list[tuple[str, str]], tree: str | None) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"{name}: expected once, found {text.count(old)} times: {old[:70]!r}")
        text = text.replace(old, new)
        for line in new.splitlines():
            if tree is not None and line not in old.splitlines() and line.strip() and line not in tree:
                raise SystemExit(f"{name}: not in the working tree: {line!r}")
    compile(text, name, "exec") if name.endswith(".py") else None
    return text


def main() -> int:
    out = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else ROOT / "dist" / "hybrid-v13a-v3net-eval4-oppa-triangle-sf16.zip"
    edits = {SEARCH_BOT: SEARCH_EDITS, RUN: RUN_EDITS}
    changed = []
    if out.resolve() == LIVE.resolve():
        raise SystemExit("the output is the live package")
    final, out = out, out.with_name(out.name + ".part")  # the name appears only once every check has passed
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
        print(target.read(RUN).decode().splitlines()[-1][-150:])
    out = out.replace(final)
    print(f"{out}: {out.stat().st_size} bytes, {len(same)} entries byte for byte as live, changed {changed}")
    print("sha256", hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
