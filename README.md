# Belief-State Search with Learned Priors for Fog-of-War Chess

[![tests](https://github.com/WilliamQiuzy/fog-of-war-chess-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/WilliamQiuzy/fog-of-war-chess-bot/actions/workflows/tests.yml)

Source code, trained models and experimental record of *Preface*, a Fog-of-War chess agent developed for
the course ladder of MIT 6.7980 (autumn 2026).

## Abstract

Fog-of-War chess is an imperfect-information variant of chess in which each player observes only the
squares to which its own pieces can move. Checks are not announced, and a side that ends its own move with
its king open to capture loses immediately. The agent presented here (hereafter "the bot") maintains a
particle-filter belief of up to 40,000 weighted candidate positions, weights the opponent's unobserved
moves with a learned opponent model, and selects its move by determinised alpha-beta search over the
heaviest candidates, using a linear evaluation function fitted to the outcomes of ladder games. Three
further elements complete the decision procedure: a risk-averse aggregation of the per-candidate values, a
residual network that derives priors from the observation history, and a conventional chess engine
(Stockfish) that is consulted on samples of the belief. In addition to the final system, the repository
documents the sixteen arena versions of the bot (2026-11-20 to 2026-12-08) and the approaches that were
evaluated and rejected; these negative results form the larger part of the experimental record.

## Demonstration

![The bot as White: true position, observation and belief](docs/demonstrations/white.gif)

**Figure 1.** The ladder version playing against itself, shown from White's side: the true position
(left), White's observation (centre) and White's belief about the pieces in the fog (right). An outline
marks each square on which an unobserved piece actually stands.

![The bot as Black: true position, observation and belief](docs/demonstrations/black.gif)

**Figure 2.** A second self-play game, shown from Black's side. Black's belief takes the piece that
captured on e4 to be a bishop and places White's queen on its initial square. The capturing piece was in
fact the queen, and Black's king is lost three moves later.

[docs/DEMONSTRATIONS.md](docs/DEMONSTRATIONS.md) explains how the frames are to be read, what the two
games show, and how further games can be recorded and rendered (`tools/demo_record.py`,
`tools/demo_render.py`).

## Method

The decision procedure comprises six components. [docs/METHOD.md](docs/METHOD.md) specifies each of them
and identifies the corresponding source code.

1. **Belief state.** The belief consists of up to 40,000 candidate positions ("particles") for the true
   board. Each observation eliminates the candidates it contradicts; the remainder are expanded by the
   moves the opponent may have made.
2. **Learned opponent model.** A small network estimates the probability of each opponent move in a given
   position. These probabilities weight the candidates. The model replaced a hand-written heuristic.
3. **Search.** Conventional alpha-beta search is applied to the heaviest candidates, each searched as a
   game of perfect information, with a linear evaluation function fitted to ladder games.
4. **Decision under uncertainty.** The values obtained over the candidates are aggregated with risk
   aversion instead of being averaged, and are corrected for what the opponent cannot observe of the bot's
   move and for a network estimate of the probability of losing the king.
5. **Advisers.** A residual network (FogNet) supplies priors: the probable locations of enemy pieces, the
   probability that the bot's king is currently in check, and the moves played by strong teams. Stockfish,
   evaluated on samples of the belief, may overrule the move chosen by the search when that move is
   clearly inferior.
6. **Openings.** A fixed set-up as Black, two safeguards concerning the queen and the knights, and a small
   table of stored lines against an opponent that repeated its games move for move.

## Principal Findings

[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) contains the complete record: every version, the local evidence
on which it was shipped, its subsequent assessment on the ladder, and the directions that were closed. In
summary:

- The largest single gain came from the simplest component: a linear evaluation function fitted by
  logistic regression to the ladder's own games (73% against the bot without it).
- Games are decided by which side wins the first piece, and pieces are lost to attackers the mover did not
  observe. The king capture that ends a game is a symptom.
- Local matches against earlier versions of the same bot repeatedly overestimated playing strength. A
  change was accepted only if it also held against a sparring partner constructed to punish hidden
  weaknesses, and ultimately only ladder results were treated as conclusive.
- Most hypotheses failed against a threshold fixed before the experiment: larger networks, additional
  time or depth, risk and material heads, a learned correction of the evaluation, search-free self-play
  reinforcement learning, a small hidden-information solve, and a network head trained on true-board
  engine values as a second opinion. The experimental record reports the figures.

## Getting Started

**Requirements.** Python 3.12, a C++17 compiler and approximately 2 GB of disk space. The code has been
run on macOS (arm64) and on Linux (x86-64; the arena and a training machine).

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt

python tools/fetch_deps.py all        # course starter kit and Stockfish 16, each verified by SHA-256
bash sprint/search/build.sh           # the C++ search library

# self-test: the bot loads its networks and the library, then exits
python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json \
    --opponent-net models/v16/opp.bin --self-test

# two short games against the course's baseline bot, with colours exchanged
python -m sprint.arena.local \
    --a "python -m sprint.bot.hybrid_bot --checkpoint models/v16/model.pt --eval-weights models/v16/eval.json --opponent-net models/v16/opp.bin --variety 6 --seed {seed}" \
    --b "python starter/baseline.py" --pairs 1 --base 20 --increment 0.2 --out runs/arena/demo

# test suite (approximately six minutes)
PYTHONDONTWRITEBYTECODE=1 python -m pytest sprint/tests tools -q -p no:cacheprovider
```

The starter kit is course material; it is downloaded from the course site and is not distributed with
this repository. Should that download no longer be available,
`tools/fetch_deps.py starter --from-file starter.zip` accepts an existing copy.

## Reproducing the Ladder Submission

```sh
tools/package_v16.sh dist/preface-v16.zip          # add --check to build it in a clean folder and play two games
```

This command writes the submission archive of version 16: the Python and C++ sources, the files in
`models/v16`, the Stockfish sources, and the `build.sh` and `run.sh` scripts invoked by the arena. Of its
120 entries, 115 are byte-identical to the package that was played on the ladder. The remaining five are
Python files that, in this tree, additionally contain an experimental second opinion (disabled by default)
and the time window of a candidate version that was never played.
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) covers the data, the training of each model and the
packaging.

## Repository Structure

| Path | Contents |
|---|---|
| `sprint/engine/` | Rules and visibility in C++, verified against the course referee |
| `sprint/search/` | Belief, opponent models, evaluation and search; C interface and Python wrapper |
| `sprint/bot/` | Protocol loop and the bots: network only, search only, and the hybrid that was played |
| `sprint/data/`, `sprint/train/` | Replay fetcher, dataset builders, and training of the networks and the evaluation |
| `sprint/arena/` | Paired local matches, blunder statistics, and analysis of the team's ladder games |
| `sprint/box/` | The packager and utilities for a rented training machine |
| `sprint/rl/` | The self-play reinforcement-learning experiment (closed) |
| `sprint/tests/` | Test suite |
| `models/` | Weights and tables of the ladder version, and of a candidate that was never played |
| `tools/` | Retrieval of the starter kit and Stockfish; packaging; recording and rendering of demonstration games |
| `analysis/` | Archive of the single-use scripts behind the figures in the experimental record |
| `docs/` | Method, experimental record, reproducibility guide and demonstrations |

The Python package is named `sprint` for historical reasons: development began as a four-day sprint. The
name has been retained so that the source tree corresponds to the packages that were played on the ladder.

## Documentation

| Document | Content |
|---|---|
| [docs/METHOD.md](docs/METHOD.md) | Specification of the final system: belief, search, evaluation, networks, adviser, opening rules, time management |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Version history, supporting evidence, negative results, diagnostic analyses and methodological lessons |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Running and packaging the released version, refitting the models, local matches |
| [docs/DEMONSTRATIONS.md](docs/DEMONSTRATIONS.md) | Two annotated self-play games and the tools that produced them |
| [models/README.md](models/README.md) | Model files, checksums and provenance |
| [analysis/README.md](analysis/README.md) | Index of the archived analysis scripts |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Third-party material and licences |

## Limitations

- The system is fitted to a single ladder: its rules, its time control (180 s + 2 s), its hardware limits
  (two cores, 4 GiB, no GPU) and the playing habits of its teams in autumn 2026. It has not been evaluated
  in any other setting.
- The models were fitted to game records obtained from the public API of the course arena. These records
  are not included in this repository, and the fetcher functions only while that API remains available.
- Results on a live ladder are obtained against a changing field: the score of a version reflects the
  opponents of that week as much as the version itself.

## Citation

```bibtex
@misc{qiu2026fogofwarchess,
  author       = {Qiu, Ziyue},
  title        = {Belief-State Search with Learned Priors for Fog-of-War Chess},
  year         = {2026},
  howpublished = {\url{https://github.com/WilliamQiuzy/fog-of-war-chess-bot}},
  note         = {Course project, MIT 6.7980; ladder version v16}
}
```

Citation metadata are also provided in [CITATION.cff](CITATION.cff).

## Licence

The code and the model files are released under the MIT licence ([LICENSE](LICENSE)).
[THIRD_PARTY.md](THIRD_PARTY.md) lists the material that is used but, with the exception of the chess
piece images, not included: the course starter kit, Stockfish (GPL-3.0), python-chess (GPL-3.0), PyTorch
and NumPy.

## Acknowledgements

The author thanks the staff of MIT 6.7980 for the game, the arena and its public game records, and the
other teams, on whose games the models were fitted.

## Use of AI Tools

Most of the code, the experiments and these documents were produced with AI coding agents (Claude Code)
under the author's direction and review.
