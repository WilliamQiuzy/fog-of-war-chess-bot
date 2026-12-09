# Models

`v16/` holds the four data files of the bot that played on the ladder as version 16 (live from
2026-12-08 19:55 UTC). `tools/package_v16.sh` puts them into a submission ZIP together with the code.

| File | SHA-256 | What it is |
|---|---|---|
| `model.pt` | `6d77b407e48212894d8f3fa3152065b9506f802005a89261250bf62d2d9938ea` | FogNet, 128 channels x 10 residual blocks, about 3.4 M parameters. Weights only (no optimiser state). Gives the search its priors: which enemy piece may stand on each square, the probability that our king is in check right now, a policy prior and a king-loss risk for each root move. |
| `eval.json` | `d4a1f3d30352a938a5468e237d3cce4894992cecea864526526bc158c2d79542` | Linear evaluation "eval-v4": piece-square tables plus 49 features per side in two game phases, fitted by logistic regression on game results. Integer weights in units of 1/16 centipawn. |
| `opp.bin` | `89ec23b795b53a844a21d91ad78e1d130f1093185833077904f4502403944726` | Learned opponent model "opp-a": two hidden layers of 512 units, full position in, 4096 from-to scores out. Weights the opponent's unseen moves in the belief. |
| `prepared.json` | `c03ab3186724771b2adac262b12d07c68814525f694015158fd57c90b247a371` | Prepared table, 196 entries, keyed by a hash of our own views and moves (see `docs/METHOD.md`). Stored moves against one opponent that repeated its games exactly. |

## Where they came from

All three learned files were fitted on game records from the course arena's public API (about 262,000
games at the time; the fetcher is `sprint/data/fetch_replays.py`). The records themselves are not part
of this repository.

- `model.pt`: `sprint/data/build_dataset.py` (18.6 M samples, including the label "does this move leave
  the mover's king capturable"), then `sprint/train/train.py`; three epochs, about 20 minutes on one
  L40S GPU. Policy top-1 accuracy on held-out games about 44%. Larger networks (192x12, 256x15) gained
  under one point and nothing in play.
- `eval.json`: `sprint/data/build_positions.py`, then `sprint/train/tune_eval.py`; the ladder games plus
  7,274 games of our own earlier bots; rows weighted by the weaker side's rating.
- `opp.bin`: `sprint/data/build_oppdata.py` (15.2 M moves by sides rated 1500 or more), then
  `sprint/train/train_opp.py`, six epochs.
- `prepared.json`: built from public game records of the ladder with one-off scripts (archived under
  `analysis/`). It only matters against that one opponent version; without the file the bot plays the
  same in every other game.

`docs/REPRODUCE.md` has the commands, and `docs/RESEARCH_LOG.md` the models that were fitted and dropped.

## Licence

The files in this folder are released under the repository's MIT licence.
