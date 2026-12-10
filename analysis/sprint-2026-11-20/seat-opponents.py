"""Add the opponent's name to every game of a seat sample (found again in the archive by its moves).
    PYTHONPATH=. python seat-opponents.py SAMPLE.json OUT.json"""
import json, sys
from pathlib import Path
from sprint.data.replay_store import _shard_paths, iter_shard_records
HOME = Path.home()
sample = json.loads(Path(sys.argv[1]).read_text())
wanted = {" ".join(moves): i for i, (moves, white, team) in enumerate(sample)}
names = {}
for shard in _shard_paths(HOME / "fow/data/replays", "compact"):
    for record in iter_shard_records(shard):
        key = " ".join(record.get("moves") or [])
        if key in wanted:
            names[wanted[key]] = (str(record.get("white")), str(record.get("black")))
out = []
for i, (moves, white, team) in enumerate(sample):
    pair = names.get(i)
    out.append([moves, white, team, (pair[1] if white else pair[0]) if pair else None])
Path(sys.argv[2]).write_text(json.dumps(out))
found = [o[3] for o in out if o[3]]
print(len(out), "games,", len(found), "with the opponent found;", len(set(found)), "different opponents")
