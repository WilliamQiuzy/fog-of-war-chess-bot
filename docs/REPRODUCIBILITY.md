# Reproducibility Guide

Reproduction is described at three levels of increasing cost. All paths below are examples; none is
hard-coded.

## 1. Running and Packaging the Released Version (minutes; any laptop)

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
python tools/fetch_deps.py all
bash sprint/search/build.sh
PYTHONDONTWRITEBYTECODE=1 python -m pytest sprint/tests tools -q -p no:cacheprovider
tools/package_v16.sh dist/preface-v16.zip --check
```

- `tools/fetch_deps.py` downloads the course starter kit into `starter/` and Stockfish 16 (source tarball
  and network file) into `third_party/stockfish-16/`, and rejects any file whose SHA-256 differs from the
  pinned value. Both folders are ignored by git.
- `sprint/search/build.sh` uses `c++` unless `CXX` is set. On Linux x86-64 it additionally builds one copy
  with `-mpopcnt` and one with `-mavx2`; all copies compute the same values, and the wrapper selects the
  fastest one the CPU supports. The arena used g++ 12.
- The tests require `starter/`, because the referee serves as the oracle for the rules. They build the
  search library themselves if it is missing.
- `--check` unpacks the archive into an empty folder, runs its `build.sh` (which compiles the search
  library and Stockfish and takes several minutes) and plays one game per colour against the starter
  baseline.

The package is written with fixed timestamps, so that identical inputs yield identical bytes. In
comparison with the package that was played as version 16 (SHA-256
`f6b646f12aed689871f2c6afdb8bdbe27ea9c6974d92a5ca337ed08c25216654`), 115 of the 120 entries are
byte-identical. The five that differ are `sprint/bot/hybrid_bot.py`, `sprint/bot/model_io.py`,
`sprint/bot/search_bot.py`, `sprint/data/features.py` and `sprint/train/model.py`, which in this tree
additionally contain the truth-head second opinion (disabled unless `--truth-checkpoint` and the options
`truth_weight` / `truth_thin` are given) and, after the tag `ladder-v16`, the first-move-time window for
prepared entries.

For reference, the limits of the arena are: two physical cores (four threads), 4 GiB, no GPU, no network,
15 s to answer `ready`, 180 s + 2 s per move, the process frozen while the opponent is to move, and an
archive of at most 128 MiB.

## 2. Refitting the Models from Game Records (hours; a GPU is beneficial)

The models were fitted to the game records available through the public API of the course arena. This
step is possible only while that API remains available; the records are not redistributed.

```sh
# all public game records, newest first, resumable; keep the request rate low (this is the course server)
python -m sprint.data.fetch_replays --out data/replays --rate 5 --workers 3
curl -s https://6s890.lids.mit.edu/api/leaderboard > data/leaderboard.json   # team ratings for weighting
```

**FogNet** (`models/v16/model.pt`)

```sh
python -m sprint.data.build_dataset --replays data/replays --out data/dataset --workers 8
python -m sprint.train.train --data data/dataset --out runs/fognet --leaderboard data/leaderboard.json \
    --channels 128 --blocks 10 --batch 2048 --lr 2e-3 --steps 30000
```

The released network was trained on 18.6 M samples from approximately 262,000 games (one game in 50 held
out); training took about 20 minutes on one L40S GPU. The packager takes `ckpt-best.pt` from the output
folder.

**Linear evaluation** (`models/v16/eval.json`)

```sh
python -m sprint.data.build_positions --replays data/replays --teams data/dataset/teams.json \
    --out data/positions --workers 8
python -m sprint.train.tune_eval --data data/positions --teams data/dataset/teams.json \
    --leaderboard data/leaderboard.json --out runs/eval \
    --drop UNSEEN_CHECK_KNIGHT --drop UNSEEN_CHECK_BISHOP --drop UNSEEN_CHECK_ROOK --drop UNSEEN_CHECK_QUEEN \
    --drop SEEN_CHECKS --drop ZONE_UNSEEN --drop STALKED_MINOR --drop STALKED_ROOK --drop STALKED_QUEEN
```

The nine dropped features yielded a slightly better fit and weaker play (see the experimental record), so
the released evaluation uses the remaining 49. The released fit ("eval-v4", 22.0 M rows, held-out loss
0.4958) additionally included 7,274 games between earlier versions of the bot. Those games are not
available here; a refit on ladder games alone therefore corresponds to the earlier "eval-v1" (held-out
loss 0.497).

**Opponent model** (`models/v16/opp.bin`)

```sh
python -m sprint.data.build_oppdata --replays data/replays --leaderboard data/leaderboard.json \
    --out data/oppdata --min-rating 1500 --workers 8
python -m sprint.train.train_opp --data data/oppdata --out runs/opp --first 512 --second 512 --epochs 6
```

The released model was fitted to 15.2 M rows, of which 0.77 M were held out.

A package can then be built from the refitted files:

```sh
python -m sprint.box.package_bot --kind hybrid --checkpoint runs/fognet/ckpt-best.pt \
    --eval-weights runs/eval/eval.json --opponent-net runs/opp/opp.bin ...   # options as in tools/package_v16.sh
```

A refit does not reproduce the released files bit for bit: the archive has grown since, the rating
snapshot differs, and GPU training is not deterministic.

## 3. Local Matches

```sh
python -m sprint.arena.local --a "<bot command A>" --b "<bot command B>" \
    --pairs 200 --base 180 --increment 2 --seed-base 31000 --out runs/arena/a-vs-b
```

The following practical points are documented in detail in [EXPERIMENTS.md](EXPERIMENTS.md):

- Two search bots replay identical games irrespective of the seed. At least one side should be given
  `--variety 6`, paired openings should be used, and `distinct_games` in the summary should be checked.
- Matches started with the same `--seed-base` share their opening variation. Each match of a comparison
  should be given its own base, or be compared against an identical-versus-identical control on the same
  base.
- Sixty-game matches cannot resolve differences smaller than approximately fifteen points of score.
- The local referee neither freezes the idle side nor limits its resources; the arena does both.
- A gain against an earlier version of the same bot frequently disappeared on the ladder. A sparring
  partner constructed to punish loose pieces was the more reliable test bed, and the ladder the only
  conclusive one.
