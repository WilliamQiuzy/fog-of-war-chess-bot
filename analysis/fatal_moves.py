"""What the losing bot believed on its last move, in hybrid-vs-hybrid games."""
import json, statistics, sys
from collections import Counter
from pathlib import Path

import chess

root = Path(sys.argv[1])
rows = []
for name in sys.argv[2:]:
    stats = {}
    for line in (root / name / "games.jsonl").read_text().splitlines():
        g = json.loads(line)
        stats[(g["pair"], g["a_is_white"])] = g
    for path in sorted((root / name).glob("pair*.json")):
        replay = json.loads(path.read_text())
        a_white = path.stem.endswith("aw")
        g = stats[(int(path.stem[4:8]), a_white)]
        if replay["result"] not in ("1-0", "0-1"):
            continue
        loser = "black" if replay["result"] == "1-0" else "white"
        loser_stats = g["a_stats"] if (loser == "white") == a_white else g["b_stats"]
        kind = "walked_in" if loser_stats["walked_in"] else "hidden" if loser_stats["failed_hidden"] else "visible" if loser_stats["failed_visible"] else "other"
        final = replay["frames"][-1]
        board = chess.Board(None)
        for square, symbol in enumerate(final["board"]):  # 64 characters, a1 first, '-' for empty
            if symbol != "-":
                board.set_piece_at(square, chess.Piece.from_symbol(symbol))
        attackers = []
        if board is not None:
            colour = chess.WHITE if loser == "white" else chess.BLACK
            king = board.king(colour)
            if king is not None:
                attackers = sorted(chess.piece_name(board.piece_type_at(sq)) for sq in board.attackers(not colour, king))
        last = None
        for text in replay["privateDiagnostics"].get(loser, "").splitlines():
            if text.startswith("{") and text.endswith("}"):
                try:
                    last = json.loads(text)
                except ValueError:
                    pass
        rows.append({"match": name, "loser": loser, "kind": kind, "plies": len(replay["frames"]) - 1,
                     "attackers": "+".join(attackers) or "?", "log": last})

print("games with a loser:", len(rows), "sample board:", repr(json.loads(next((root / sys.argv[2]).glob("pair*.json")).read_text())["frames"][-1]["board"])[:90])
def band(p):
    return "p_loss<0.02" if p < 0.02 else "0.02-0.2" if p < 0.2 else "0.2-0.6" if p < 0.6 else ">=0.6"
for kind in ("walked_in", "hidden", "visible"):
    sub = [r for r in rows if r["kind"] == kind and r["log"]]
    if not sub:
        continue
    print(f"\n== {kind}: {len(sub)} losses; black {sum(r['loser'] == 'black' for r in sub)}, white {sum(r['loser'] == 'white' for r in sub)}")
    print("   engine's own estimate of losing at once with the move it played:", dict(Counter(band(r["log"].get("p_loss", 0)) for r in sub)))
    print("   attackers:", dict(Counter(r["attackers"] for r in sub).most_common(8)))
    print("   fatal move number: median", statistics.median(r["log"].get("n", 0) for r in sub),
          "| particles median", statistics.median(r["log"].get("particles", 0) for r in sub),
          "| <=5 particles:", sum(r["log"].get("particles", 0) <= 5 for r in sub),
          "| degraded:", sum(bool(r["log"].get("degraded")) for r in sub),
          "| recoveries>0:", sum(r["log"].get("recoveries", 0) > 0 for r in sub))
    if kind == "hidden":
        print("   belief mass on 'I am in check' (check_mass):", dict(Counter("<0.05" if r["log"].get("check_mass", 0) < 0.05 else "0.05-0.5" if r["log"].get("check_mass", 0) < 0.5 else ">=0.5" for r in sub)))
        print("   network-blended target (check_target):", dict(Counter("<0.05" if r["log"].get("check_target", 0) < 0.05 else "0.05-0.5" if r["log"].get("check_target", 0) < 0.5 else ">=0.5" for r in sub)))
    for r in sub[:4]:
        log = r["log"]
        print("   e.g.", r["loser"], "move", log.get("n"), log.get("move"), "by", r["attackers"], {k: log.get(k) for k in ("p_loss", "p_hidden", "value", "particles", "depth", "check_mass", "check_target", "degraded")})
