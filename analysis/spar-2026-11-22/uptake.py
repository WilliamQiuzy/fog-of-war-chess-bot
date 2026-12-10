"""When a side leaves a piece to be won (the one-move judge, 300 cp or more, at level material): how often does
the other side's very next move win material (its own move judged +300 or more)?  For our ladder games by
opponent strength, and for local matches.
    PYTHONPATH=. python uptake.py ladder VERSION | MATCH_DIR [...]
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
from sprint.starter_rules import FowBoard  # noqa: E402


def scan(frames, label_of, c):
    truth = FowBoard()
    judged = []
    for t, frame in enumerate(frames[1:]):
        white = t % 2 == 0
        move = chess.Move.from_uci(frame["move"])
        try:
            value = fp.judge(truth, move, white)
        except Exception:  # noqa: BLE001
            value = 0
        judged.append((white, value, abs(fp.balance(frames[t]["board"], white)) <= 2))
        truth.push(move)
    for t in range(len(judged) - 1):
        white, value, level = judged[t]
        if not level:
            continue
        who = label_of(white)
        c[(who, "moves")] += 1
        if -900 < value <= -300:
            c[(who, "left")] += 1
            c[(who, "taken")] += judged[t + 1][1] >= 300


if __name__ == "__main__":
    if sys.argv[1] == "ladder":
        rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
        c = collections.Counter()
        for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
            g = json.loads(path.read_text())
            white = g["white"] == "Preface"
            if (g["whiteVersion"] if white else g["blackVersion"]) != int(sys.argv[2]):
                continue
            other = g["black"] if white else g["white"]
            band = "1850+" if rating.get(other, 0) >= 1850 else "below 1850"
            scan(g["frames"], lambda w: ("we" if w == white else "they") + " vs " + band, c)
        names = sorted({k[0] for k in c})
    else:
        c = collections.Counter()
        for folder in sys.argv[1:]:
            for path in sorted(Path(folder).glob("pair*.json")):
                d = json.loads(path.read_text())
                if d.get("failedSide"):
                    continue
                a_white = d["white"] == "A"
                scan(d["frames"], lambda w: Path(folder).name + " " + ("A" if w == a_white else "B"), c)
        names = sorted({k[0] for k in c})
    for who in names:
        left, taken, moves = c[(who, "left")], c[(who, "taken")], c[(who, "moves")]
        print(f"   {who:24s} leaves a piece {1000 * left / max(1, moves):5.1f} per 1000 level moves ({left} of {moves}); the reply wins material after {taken} of them ({taken / max(1, left):.0%})")
