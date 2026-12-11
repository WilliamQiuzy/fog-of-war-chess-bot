# Supplementary Analysis Scripts (Archive)

This directory archives the single-use scripts behind the figures reported in
[`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md). The scripts are preserved as they were run, in one folder
per research question and date. They constitute a record and are not intended as a toolkit:

- The scripts are **neither maintained nor tested**. Many of them expect files that are not part of this
  repository: the replay archive, datasets, match records and intermediate tables.
- Paths refer to the author's working layout (`~/fow-sprint/repo` for this code, `~/fow-sprint/data` for
  the replay archive, `~/fow-sprint/runs` for outputs); machine names and account identifiers have been
  replaced by placeholders such as `<ip>` and `<team-player-id>`. Paths must be adapted before a script can
  be run.
- Scripts that only started, stopped or synchronised the rented machine are omitted, as are unedited
  working notes; the curated record is `docs/EXPERIMENTS.md`.
- Folder names are the original identifiers of the working archive. They are cited under these names in
  the source code and in the experimental record and are therefore preserved unchanged. Appendix A of
  `docs/EXPERIMENTS.md` relates the folders to the sections of the record.
- Team names in the scripts are those on the course's public leaderboard.

| Folder | Subject |
|---|---|
| `sprint-2026-11-20`, `sprint-2026-11-21` | Initial development phase: match queues, blunder and material statistics, belief quality, seat replays |
| `solve-2026-11-21` | Three-ply hidden-information solve on top of the search |
| `eval-sf-2026-11-22`, `calib-2026-11-23` | Evaluation fitted with engine labels; calibration of the belief's risk |
| `leader-2026-11-22`, `openings-2026-11-22`, `spar-2026-11-22` | Analysis of the leading team's play; opening statistics; the sparring partner |
| `clone-2026-11-23`, `repeat-2026-11-23` | Policy cloning of strong teams from their games; opponents that repeat games |
| `crossing-2026-11-23`, `induce-2026-11-23`, `fogvalue-2026-11-23` | Hidden attacks: exposure to them, inducing them, and the value of hidden information |
| `rl-2026-11-24`, `rl-2026-11-25` | Search-free self-play reinforcement learning, two rounds |
| `target2000-2026-11-28` | Sources of the gap to the stronger teams; the set-up as Black |
| `evalnet-2026-12-01` | A small network added to the linear evaluation; conversion of a material lead |
| `longshot-2026-12-02` | The hidden-information solve at full size against the sparring partner |
| `scientist-2026-12-03` | An independent audit of the claims made up to that date |
| `enginebelief-2026-12-03` | Stockfish as adviser on samples of the belief |
| `train-2026-12-04` | Network head trained on true-board engine values; the "truth ruler" (regret on the true board); set-up trap; queen guard |
| `handover-2026-12-08`, `last-2026-12-08` | Prepared lines against a deterministic opponent; recognition of that opponent by its first-move time |
| top-level `*.py` | Early statistics over ladder games (king hazard, piece losses, risk calibration, team profiles) |
