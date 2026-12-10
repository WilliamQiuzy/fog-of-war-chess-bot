#!/bin/bash
# Our ladder record of one version, once it has WANT games (or after HOURS):
#     watch_version.sh VERSION SINCE OUT_JSON [WANT=150] [HOURS=30]
# SINCE is the version's activation time (2026-12-06T18:14).  One walk of the public game list every 15 minutes
# (2 s between pages); at the end the record by colour and how the games ended.  WANT=0 prints at once.
# Kept here because the session scratchpad that held watch-v12c.sh / watch-v13.sh was cleared on 12-06.
version="$1"; since="$2"; out="$3"; want="${4:-150}"; hours="${5:-30}"; n=0; got=0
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
    except Exception:
        break
    games += data["games"]; cursor = data.get("nextCursor")
    if not cursor or any(g["createdAt"] < since for g in data["games"]):
        break
    time.sleep(2)
mine = [g for g in games if (g["whiteVersion"] if g["whitePlayerId"] == me else g["blackVersion"]) == int(version)]
json.dump(mine, open(out, "w"))
print(len(mine))
PY
}
got=$(pull || echo 0); got="${got:-0}"
until [ "$got" -ge "$want" ] || [ "$n" -ge "$((hours * 4))" ]; do
  n=$((n + 1)); /bin/sleep 900; got=$(pull || echo 0); got="${got:-0}"
done
python3 -I - "$me" "$version" "$out" <<'PY'
import collections, json, sys, time
me, version, out = sys.argv[1:4]
games = json.load(open(out))
by = {"W": [0.0, 0], "B": [0.0, 0]}
ends = collections.Counter()
for g in games:
    white = g["whitePlayerId"] == me
    points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
    by["W" if white else "B"][0] += points; by["W" if white else "B"][1] += 1
    ends[(g["reason"], "won" if points == 1 else "drawn" if points == 0.5 else "lost")] += 1
total, count = by["W"][0] + by["B"][0], by["W"][1] + by["B"][1]
print(time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), f"v{version}: {count} games, {total} points = {total / max(count, 1):.1%};"
      f" White {by['W'][0]} of {by['W'][1]}, Black {by['B'][0]} of {by['B'][1]}")
print("ended:", dict(ends))
PY
