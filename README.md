# Fog-of-War Chess Bot ("Preface")

A bot for Fog-of-War chess, written for the bot ladder of MIT 6.7980 in autumn 2026, together with
the record of how it was built and of what did not work. [中文说明](README.zh-CN.md)

In Fog-of-War chess a player sees only the squares its own pieces can move to. Nobody is told of a check;
a side that ends its own move with its king open to capture loses at once. The bot keeps a weighted set of positions the opponent might really
be in, searches on those, and lets small networks and a chess engine advise it.

**Standing.** Team "Preface": rating 1887, 11th of 65 teams on 2026-12-10 00:00 UTC, with the ladder
still open (the leader was at 2188). The goal of the last weeks, a rating of 2000, was not reached.
<!-- Final standing: fill in when the ladder has closed. -->

## How the bot plays

1. **Belief.** Up to 40,000 candidate positions ("particles") for the true board. Each observation removes
   the candidates it contradicts; the rest are expanded by the moves the opponent may have made.
2. **Learned opponent model.** A small network gives the probability of each opponent move in a position.
   It weights the candidates, and replaced a hand-written guess.
3. **Search.** Ordinary alpha-beta on the heaviest candidates, each searched as if both sides saw the
   board, with a linear evaluation fitted on ladder games.
4. **Choice under fog.** The values over the candidates are combined with risk aversion, not averaged,
   and corrected for what the opponent cannot see of our move and for the network's estimate of the
   chance of losing the king.
5. **Advisers.** A network (FogNet) supplies priors: where enemy pieces probably stand, whether our king
   is in check right now, which moves strong teams play. Stockfish, run on samples of the belief, may
   overrule the search's move when it is clearly worse.
6. **Openings.** A fixed set-up as Black, two guards for the queen and the knights, and a small table of
   stored lines against an opponent that repeated its games move for move.

`docs/METHOD.md` explains each part and names the code behind it.

## Results

Performance rating of each version from its own ladder games (K = 8, so the displayed team rating lags):

| Version | Live from (UTC) | Main change | Ladder games | Performance |
|---|---|---|---|---|
| v2 | 2026-11-20 | network priors + search | 108 | 1724 ± 39 |
| v7 | 2026-11-20 | evaluation fitted on ladder games, risk-averse choice, pruning | 116 | 1819 ± 38 |
| v9 | 2026-11-21 | learned opponent model in the belief | 130 | 1921 ± 36 |
| v12 | 2026-12-04 | Stockfish as adviser on the belief | 300 | 1857 |
| v13 | 2026-12-06 | new set-up as Black | 130 | 1851 |
| v14 | 2026-12-07 | queen guard, knights before the d-pawn | 100 | 1858 |
| v16 | 2026-12-08 | prepared lines, 1.d4 as White | 100 | 1848 |

The versions from v12 on cannot be told apart on the ladder, while the field around them kept improving.
`docs/RESEARCH_LOG.md` has every version, the local evidence each was shipped on, and the directions
that were closed.

What the work showed, in short:

- The largest single gain was the plainest: a linear evaluation fitted by logistic regression on the
  ladder's own games (73% against the bot without it).
- Games are decided by who wins the first piece, and pieces are lost to attackers the mover did not see.
  King captures at the end are the symptom.
- Local matches against our own bots overstated strength again and again. A change was trusted only when
  it also held against a sparring partner built to punish, and in the end only the ladder counted.
- Most ideas failed against a mark fixed before the experiment: bigger networks, more time or depth,
  risk and material heads, a learned correction of the evaluation, search-free self-play reinforcement
  learning, a small hidden-information solve, a truth-taught second opinion. The log gives the numbers.

## Quick start

Requirements: Python 3.12, a C++17 compiler, about 2 GB of disk. The code ran on macOS (arm64) and on Linux
(x86-64, the arena and a training machine).

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

python tools/fetch_deps.py all        # course starter kit and Stockfish 16, each checked by SHA-256
bash sprint/search/build.sh           # the C++ search library

# the bot loads its networks and the library, then exits
python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json \
    --opponent-net models/v16/opp.bin --self-test

# two short games against the course's baseline bot, colours swapped
python -m sprint.arena.local \
    --a "python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json --opponent-net models/v16/opp.bin --variety 6 --seed {seed}" \
    --b "python starter/baseline.py" --pairs 1 --base 20 --increment 0.2 --out runs/arena/demo

# the tests (about six minutes)
PYTHONDONTWRITEBYTECODE=1 python -m pytest sprint/tests tools -q -p no:cacheprovider
```

The starter kit is the course's material and is downloaded from the course site, not shipped here. If
that download is no longer available, `tools/fetch_deps.py starter --from-file starter.zip` takes a copy
you already have.

## The ladder package

```sh
tools/package_v16.sh dist/preface-v16.zip          # add --check to build it in a clean folder and play two games
```

This writes the submission ZIP of version 16: the Python and C++ sources, the files in `models/v16`,
Stockfish's sources, and the `build.sh` / `run.sh` the arena calls. Of its 120 entries, 115 are
byte-identical to the package that played; the other five are Python files that in this tree also carry
an experimental second opinion, switched off by default, and the time window of a candidate that never
played. `docs/REPRODUCE.md` covers the data, the
training of each model and the packaging.

## Layout

| Path | Contents |
|---|---|
| `sprint/engine/` | Rules and visibility in C++, checked against the course referee |
| `sprint/search/` | Belief, opponent models, evaluation, search; C interface and Python wrapper |
| `sprint/bot/` | Protocol loop and the bots: network only, search only, and the hybrid that played |
| `sprint/data/`, `sprint/train/` | Replay fetcher, dataset builders, training of the networks and the evaluation |
| `sprint/arena/` | Paired local matches, blunder statistics, reading our ladder games |
| `sprint/box/` | The packager and helpers for a rented training machine |
| `sprint/rl/` | The self-play reinforcement-learning experiment (closed) |
| `sprint/tests/` | The test suite |
| `models/` | Weights and tables of the ladder version, and of a candidate that never played |
| `tools/` | Fetching the starter kit and Stockfish; packaging |
| `analysis/` | Archive of the one-off scripts behind the numbers in the research log |
| `docs/` | `METHOD.md`, `RESEARCH_LOG.md`, `REPRODUCE.md` |

The Python package is called `sprint` because the bot began as a four-day sprint; the name stayed so that
this tree matches the packages that played.

## Limits

- Everything is fitted to one ladder: its rules, its time control (180 s + 2 s), its hardware limits
  (two cores, 4 GiB, no GPU) and the habits of its teams in autumn 2026. Nothing here was tested elsewhere.
- The models were fitted on game records from the course arena's public API. Those records are not in
  this repository; the fetcher only works while that API does.
- Ratings come from a live ladder with a moving field. The error bars are one standard error on a
  performance rating and say nothing about how the field changed between versions.

## Licence and credits

The code and the model files are under the MIT licence (`LICENSE`). `THIRD_PARTY.md` lists what is used
but not included: the course's starter kit, Stockfish (GPL-3.0), python-chess (GPL-3.0), PyTorch, NumPy.

Thanks to the staff of MIT 6.7980 for the game, the arena and its public game records, and to the other
teams, whose games are what the models were fitted on.

Most of the code, the experiments and these documents were produced with AI coding agents (Claude Code)
under the author's direction and review.
