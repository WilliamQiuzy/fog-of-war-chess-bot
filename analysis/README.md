# Analysis scripts (archive)

One-off scripts behind the numbers in `docs/RESEARCH_LOG.md`, kept as they were run, one folder per
question and date. They are a record, not a toolkit:

- They are **not maintained and not tested**. Many expect files that are not in this repository: the
  replay archive, datasets, match records, intermediate tables.
- Paths point at the author's working layout (`~/fow-sprint/repo` for this code, `~/fow-sprint/data` for
  the replay archive, `~/fow-sprint/runs` for outputs); machine names and account identifiers were
  replaced by placeholders such as `<ip>` and `<team-player-id>`. Expect to adapt paths before running one.
- Scripts that only started, stopped or synchronised the rented machine are left out, as are raw working
  notes; the curated record is `docs/RESEARCH_LOG.md`.
- Team names in the scripts are those on the course's public leaderboard.

| Folder | Question |
|---|---|
| `sprint-2026-11-20`, `sprint-2026-11-21` | First sprint: match queues, blunder and material statistics, belief quality, seat replays |
| `solve-2026-11-21` | Three-ply hidden-information solve on top of the search |
| `eval-sf-2026-11-22`, `calib-2026-11-23` | Evaluation fitted with engine labels; calibration of the belief's risk |
| `leader-2026-11-22`, `openings-2026-11-22`, `spar-2026-11-22` | What the leading team does differently; opening statistics; the punishing sparring partner |
| `clone-2026-11-23`, `repeat-2026-11-23` | Cloning a strong team's choices from its games; opponents that repeat games |
| `crossing-2026-11-23`, `induce-2026-11-23`, `fogvalue-2026-11-23` | Hidden attacks: who walks into them, who induces them, what the fog is worth |
| `rl-2026-11-24`, `rl-2026-11-25` | Search-free self-play reinforcement learning, two rounds |
| `target2000-2026-11-28` | Where the gap to the stronger teams comes from; the set-up as Black |
| `evalnet-2026-12-01` | A small network added to the linear evaluation; conversion of a won piece |
| `longshot-2026-12-02` | The hidden-information game at full size against the sparring partner |
| `scientist-2026-12-03` | An independent audit of the claims so far |
| `enginebelief-2026-12-03` | Stockfish as adviser on samples of the belief |
| `train-2026-12-04` | Truth-taught network head; the "truth ruler" (regret on the true board); set-up trap; queen guard |
| `handover-2026-12-08`, `last-2026-12-08` | Prepared lines against a deterministic opponent; recognising it by its first-move time |
| top-level `*.py` | Early statistics over ladder games (king hazard, piece losses, risk calibration, team profiles) |
