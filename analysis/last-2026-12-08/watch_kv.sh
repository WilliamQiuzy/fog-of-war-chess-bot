#!/bin/bash
# Tell when our version VERSION has played Knight Vision (or after HOURS), with the version's record so far:
#     watch_kv.sh VERSION SINCE OUT_JSON [HOURS=12] [SKIP=0]
# One walk of the public game list every 15 minutes (2 s between pages), as watch_version.sh.  SKIP: games
# against Knight Vision already read (the watcher ends at the next one).
version="$1"; since="$2"; out="$3"; hours="${4:-12}"; skip="${5:-0}"; n=0
api=https://6s890.lids.mit.edu/api
me=<team-player-id>
pull() {
  python3 -I - "$api" "$me" "$version" "$since" "$out" <<'PY'
import json, sys, time, urllib.request
api, me, version, since, out = sys.argv[1:6]
games, cursor = [], None
for page in range(12):
    url = f"{api}/games?limit=50&sort=played&order=desc&player={me}" + (f"&cursor={cursor}" if cursor else "")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1"}), timeout=30) as reply:
            data = json.load(reply)
        page_games = data["games"]
    except Exception:
        sys.exit(1)
    games += page_games; cursor = data.get("nextCursor")
    if not cursor or any(g["createdAt"] < since for g in page_games):
        break
    time.sleep(2)
mine = [g for g in games if (g["whiteVersion"] if g["whitePlayerId"] == me else g["blackVersion"]) == int(version)]
json.dump(mine, open(out, "w"))
print(sum("knight-vision" in (g["whitePlayerId"], g["blackPlayerId"]) for g in mine))
PY
}
got=$(pull || echo 0); got="${got:-0}"
until [ "$got" -gt "$skip" ] || [ "$n" -ge "$((hours * 4))" ]; do
  n=$((n + 1)); /bin/sleep 900; got=$(pull || echo "$got"); got="${got:-0}"
done
python3 -I - "$me" "$version" "$out" <<'PY'
import json, sys, time
me, version, out = sys.argv[1:4]
games = sorted(json.load(open(out)), key=lambda g: g["createdAt"])
def points(g):
    white = g["whitePlayerId"] == me
    return 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
w = [g for g in games if g["whitePlayerId"] == me]; b = [g for g in games if g["whitePlayerId"] != me]
print(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), f"v{version}: {len(games)} games, {sum(map(points, games))} points;"
      f" White {sum(map(points, w))} of {len(w)}, Black {sum(map(points, b))} of {len(b)}")
for g in games:
    if "knight-vision" in (g["whitePlayerId"], g["blackPlayerId"]):
        print("Knight Vision:", g["createdAt"][:16], "we were", "White" if g["whitePlayerId"] == me else "Black", "points", points(g), g["plies"], "plies", g["reason"], g["id"])
PY
