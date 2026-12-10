# Reproducing the bot

Three levels, from cheap to expensive. Paths below are examples; nothing is hard-coded to them.

## 1. Run and package the shipped version (minutes, any laptop)

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python tools/fetch_deps.py all
bash sprint/search/build.sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest sprint/tests tools -q -p no:cacheprovider
tools/package_v16.sh dist/preface-v16.zip --check
```

- `tools/fetch_deps.py` downloads the course's starter kit into `starter/` and Stockfish 16 (source tarball
  and network file) into `third_party/stockfish-16/`, and refuses any file whose SHA-256 is not the pinned
  one. Both folders are ignored by git.
- `sprint/search/build.sh` uses `c++` unless `CXX` is set. On Linux x86-64 it also builds a copy with
  `-mpopcnt` and one with `-mavx2`; all copies compute the same values and the wrapper picks the fastest
  one the CPU supports. The arena built with g++ 12.
- The tests need `starter/` (the referee is the oracle for the rules). They build the search library
  themselves if it is missing.
- `--check` unpacks the ZIP into an empty folder, runs its `build.sh` (which compiles the search library
  and Stockfish, several minutes) and plays one game per colour against the starter baseline.

The package is written with fixed timestamps, so the same inputs give the same bytes. Against the package
that played as version 16 (SHA-256 `f6b646f12aed689871f2c6afdb8bdbe27ea9c6974d92a5ca337ed08c25216654`), 115 of the
120 entries are byte-identical; the five that differ are `sprint/bot/hybrid_bot.py`,
`sprint/bot/model_io.py`, `sprint/bot/search_bot.py`, `sprint/data/features.py` and
`sprint/train/model.py`, which in this tree also carry the truth-head second opinion (off unless
`--truth-checkpoint` and the options `truth_weight` / `truth_thin` are given) and, after the tag
`ladder-v16`, the first-move-time window for prepared entries.

The arena's limits, for reference: two physical cores (four threads), 4 GiB, no GPU, no network, 15 s to
answer `ready`, 180 s + 2 s per move, the process frozen while the opponent moves, ZIP at most 128 MiB.

## 2. Refit the models from game records (hours, one GPU helps)

The models were fitted on the game records of the course arena's public API. This step only works
while that API is available; the records are not redistributed.

```sh
# all public game records, newest first, resumable; be gentle with the server
python -m sprint.data.fetch_replays --out data/replays --rate 5 --workers 3
curl -s https://6s890.lids.mit.edu/api/leaderboard > data/leaderboard.json   # team ratings for weighting
```

**FogNet** (`models/v16/model.pt`)

```sh
python -m sprint.data.build_dataset --replays data/replays --out data/dataset --workers 8
python -m sprint.train.train --data data/dataset --out runs/fognet --leaderboard data/leaderboard.json \
    --channels 128 --blocks 10 --batch 2048 --lr 2e-3 --steps 30000
```

The shipped network saw 18.6 M samples from about 262,000 games (one game in 50 held out) and took about
20 minutes on one L40S GPU. `ckpt-best.pt` in the output folder is what the packager takes.

**Linear evaluation** (`models/v16/eval.json`)

```sh
python -m sprint.data.build_positions --replays data/replays --teams data/dataset/teams.json \
    --out data/positions --workers 8
python -m sprint.train.tune_eval --data data/positions --teams data/dataset/teams.json \
    --leaderboard data/leaderboard.json --out runs/eval \
    --drop UNSEEN_CHECK_KNIGHT --drop UNSEEN_CHECK_BISHOP --drop UNSEEN_CHECK_ROOK --drop UNSEEN_CHECK_QUEEN \
    --drop SEEN_CHECKS --drop ZONE_UNSEEN --drop STALKED_MINOR --drop STALKED_ROOK --drop STALKED_QUEEN
```

The nine dropped features fitted slightly better and played worse (see the research log), so the shipped
evaluation uses the remaining 49. The shipped fit ("eval-v4", 22.0 M rows, held-out loss 0.4958) also
included 7,274 games between our own earlier bots; those games are not available here, so a refit on
ladder games alone corresponds to the earlier "eval-v1" (held-out loss 0.497).

**Opponent model** (`models/v16/opp.bin`)

```sh
python -m sprint.data.build_oppdata --replays data/replays --leaderboard data/leaderboard.json \
    --out data/oppdata --min-rating 1500 --workers 8
python -m sprint.train.train_opp --data data/oppdata --out runs/opp --first 512 --second 512 --epochs 6
```

The shipped model was fitted on 15.2 M rows, 0.77 M of them held out.

Then package with your own files:

```sh
python -m sprint.box.package_bot --kind hybrid --checkpoint runs/fognet/ckpt-best.pt \
    --eval-weights runs/eval/eval.json --opponent-net runs/opp/opp.bin ...   # options as in tools/package_v16.sh
```

A refit will not reproduce the shipped files bit for bit: the archive has grown since, the rating snapshot
differs, and GPU training is not deterministic.

## 3. Local matches

```sh
python -m sprint.arena.local --a "<bot command A>" --b "<bot command B>" \
    --pairs 200 --base 180 --increment 2 --seed-base 31000 --out runs/arena/a-vs-b
```

Lessons that cost us time (details in `RESEARCH_LOG.md`):

- Two search bots replay identical games whatever the seed. Give at least one side `--variety 6`, use paired
  openings, and read `distinct_games` in the summary.
- Matches started with the same `--seed-base` share their opening luck. Give each match of a comparison its
  own base, or compare against an identical-versus-identical control on the same base.
- Sixty-game matches resolve nothing under about fifteen points of score.
- The local referee does not freeze the idle side or limit its resources; the arena does both.
- A gain against our own bot often vanished on the ladder. A sparring partner built to punish loose pieces
  was the better test bed, and the ladder the only final one.
