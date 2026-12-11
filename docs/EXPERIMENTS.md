# Experimental Record (2026-11-17 to 2026-12-09)

Fog-of-War chess bot of team "Preface" on the course ladder of MIT 6.7980.

This document records every approach that was evaluated, the criterion against which it was measured, and the outcome. Most of the results are negative, and these constitute the principal value of the record: nearly every idea reported below improved some offline metric without increasing the number of games the bot won. The final system is specified in [METHOD.md](METHOD.md); mechanisms are referred to here by name only.

## Notation and Conventions

- **Times** are UTC, dates ISO. The ladder's time control is 180 s + 2 s per move on 2 physical cores (4 hardware threads), 4 GiB, no GPU, no network; a bot is frozen while the opponent moves. Ratings are Elo with K = 8.
- **Scores** are points over games. "±" denotes one standard error unless stated otherwise; "(a..b)" is a 95% interval from resampling games.
- **Elo differences between ladder versions** compare each version's score with the score expected against its opponents' ratings at the time of the reading. The field became stronger over the period, so readings taken on different days are not on exactly the same scale.
- **Opponent strength.** Where results are split by the opponents' ladder rating, the bands are named in order (lowest to top) and "strong teams" means the upper bands of the day; the numerical values are omitted from this record, as are ratings and places on the ladder.
- **Names.** Arena versions are v2 ... v16. Local candidates are c2 ... c7b. Evaluation fits are `eval-vN`, opponent networks `opp-x`. Names in code font such as `aversion` are options of the search (see METHOD.md).
- **Mark**: a pre-registered pass/fail threshold, that is, one recorded before the experiment was run.
- **Live, shipped**: a version is *live* while it is the team's active version in the arena; *shipped* refers to a version or component included in an activated package.
- **Man**: any piece or pawn. **Level material**: neither side ahead. **First a piece up**: a material lead of 3 or more that still stands two plies later. **Walk-in**: a man moved onto a square attacked by a man the mover does not see.
- **Local test beds.**
  - *Mirror match*: against an earlier version of our own bot, colour-swapped pairs; either the ladder control (180+2) or a quick control (90 s + 1 s with the time plan halved). From 2026-11-20 both bots open each pair with the same seeded two-move book line.
  - *Outside opponents*: the old ladder version v2, a bot that plays the policy network without search, and Misty (a third-party open-source engine with the Obscuro architecture).
  - *Sparring partner* (from 2026-11-22): v10 whose belief is replaced by the true position before 6% of its moves. It exploits hidden weaknesses in the manner of the stronger ladder teams.
  - *Ladder-replay judge*: candidate settings are fed the observations and real moves of our own ladder games, and every decision is judged on the true board.
  - *Truth ruler* (from 2026-12-04): Stockfish depth-8 values of every legal move on the true board; a move's regret is the best legal move's value minus its own.
- **Computing resources**: a laptop (one clean match at a time, about 55 games per hour) and, for the larger runs, a rented machine with two L40S GPUs and 96 vCPUs. Hours used are given where they were recorded.
- **Scripts** are referenced by folder as `analysis/<folder>`. They are single-use analysis scripts; the data files they read are not necessarily part of the release.

## 1. Summary

**Final state.** Arena version v16 was live when development was concluded on 2026-12-09 and remained live thereafter. The ladder closes on 2026-12-10.

**Ladder results.** Two improvements were clearly measurable on the ladder, on 2026-11-20 and 2026-11-21: v7 performed approximately 95 Elo above v2, and v9 approximately 100 Elo above v7. No version shipped subsequently (v10 on 2026-11-22 to v16 on 2026-12-08) was measurably stronger than v9, while several other teams improved. The project's own target was not reached: an independent review on 2026-12-03 expressed it as a score of 73.9% against the opponents of that day, whereas the bot scored 61.7%.

**Principal findings.**

1. **Games are decided by the first piece won, and that piece is lost to men the mover does not see.** In v9's first 130 ladder games the bot scored 62 of 64 when it was first a piece up and 4 of 38 when the opponent was. The king capture that ends a game is a late symptom. Additional thinking time, greater depth and larger networks had no measurable effect (Section 4.4); the limiting factor is the content of the belief, not the reach of the search.
2. **The large gains came early and from fitting to the Fog-of-War game itself.** An evaluation fitted to ladder game results (72.8% of 151 against the then-live bot) and a learned model of the opponent's unseen moves were the two major steps. Thereafter every candidate was worth a few percent at most, below the resolution of the test beds.
3. **Local gains did not transfer, and the truth ruler explains why.** The Stockfish adviser (v12) met both of its match marks (56.2% ± 1.3% of 1200 against v10, +5.9 ± 1.7 points against the sparring partner) and reduced the bot's own regret on the ladder from 3.77% to 2.95% per move. The opponents' regret against us fell by a similar amount, so the net changed by +0.04% (−0.18..+0.24) and the ladder showed no difference (v12 − v11 = −20 Elo, −76..+31). About 45% of all regret in this game is never collected by the other side. Ladder results reflect the net, not a side's own accuracy.
4. **The gap to the strongest teams is one of knowledge, not of caution.** Every cautious term made the bot safer per move and no stronger in games. The strongest team, Greek Gift, takes more of the captures it should take (78% of must-takes) and moves onto fewer hidden mines than any other team; conversion of a lead simply follows the difference in strength. No rule applied on top of our present belief supplies the knowledge that team has.
5. **A substantial part of the work concerned measurement.** Small local matches, shared seeds, repeated games, overlapping test sets and judges that shared a candidate's blind spot each produced at least one incorrect conclusion (Sections 5.6, 5.7 and 6).

## 2. Version History

Elo differences among v2, v7 and v9 are with one standard error; later ones with 95% resampling intervals. Version v1 was a network-only package that was validated and never activated.

| Arena version | Live from (UTC) | Change | Local evidence before shipping | Ladder result | Assessment |
|---|---|---|---|---|---|
| v2 | 2026-11-20 01:55 | First search bot: particle belief, alpha-beta inside each particle, priors from a 128×10 observation network ("hybrid") | 58.1% of 400 against the same bot with a smaller network; 59.3% ± 6.8% of 200 against Misty; 16–0 and 11–0 against two language-model opponents (Claude, GPT) | 108 games, 63.5 points | Overestimated by the local results |
| v3–v6 | never activated | v3: dry run. v4 = c4: risk head, `eval-v1`, risk options. v5: same play, faster build. v6 = c6: c4 + risk-averse aggregation, transposition table and pruning | c4: 72.5% of 213 against v2 (65.6% of 400 once paired book openings were used), 72.0% against Misty. c6: 64.6% of 400 against c4, 73.6% of 400 against v2, 78.8% of 200 against Misty | — | Validated only |
| v7 | 2026-11-20 15:31 | c6 + hand-written opponent model in the belief, 40000 particles, time plan | 56.2% of 400 against c6; 74.1% of 303 against v2 (c6: 73.6%); 79.5% of 200 against Misty (c6: 78.8%) | 116 games, 71 points; +95 ± 54 Elo against v2 | A measurable step, almost entirely attributable to the c4/c6 content |
| v8 | uploaded 2026-11-20, never activated | v7 + `eval-v4`, `unaware=0.3`, `aversion=3`, `deepen_fraction=0.15` | 54.5% of 400 (90+1) and 57.8% of 200 (180+2) against v7; 79.1% of 400 against v2 | — | Superseded by v9 |
| v9 | 2026-11-21 03:07 | v8 + learned opponent model (`opp-a`) | 62.4% of 440 against v7; 52.4% of 441 against v8 (49.2% of 240 in the clean 180+2 run); 85.4% of 400 against v2; 86.6% of 400 against the policy-only bot; 79.0% of 200 against Misty | 130 games, 86.5 points; +102 ± 52 Elo against v7; at retirement 187 games, 122 points | Largest measured step on the ladder |
| v10 | 2026-11-22 06:08 | v9 without the network's square prior in the particle weights | Ladder-replay judge passed out of sample (238 games); 53.8% ± 2.6% of 300 against v9 | 287 games: −22 ± 37 Elo against v9 read by the same ratings. 1,492 games in all, 60.4% | Indistinguishable from v9 |
| v11 | 2026-12-01 01:31 | v10 + a fixed Black set-up ("slav") | A null result: Black with the set-up 52.2%, without 54.2%, difference −1.9% ± 3.2% (600 pairs, error clustered by opening line) | 402 games, 60.7%; Black 56.8% of 139 against v10's 57–58% | Indistinguishable from v10; the set-up later proved exploitable (v13) |
| v12 | 2026-12-04 04:33 | v11 + Stockfish 16 as adviser on the belief | Offline mark missed; both match marks met: +5.9 ± 1.7 points against the sparring partner, 56.2% ± 1.3% of 1200 against v10 | 300 games, 59.5%; v12 − v11 = −20 Elo (−76..+31) | Indistinguishable from v11 |
| v13 | 2026-12-06 18:14 | Black set-up "triangle" (no bishop to f5) | No match (a mirror cannot see the hole). Scripted openings: "slav" a piece down in 4 of 5 trap lines, "triangle" in none of 12 | 124 games, 62.9%; as Black 0 of 62 a piece down at ply 16 (v12: 13 of 150) | The fix is effective; indistinguishable from v12 |
| v14 | 2026-12-07 17:57 | Two opening rules for White: queen guard for the adviser, knight before the d-pawn | Replays on the ladder clock only | 100 games, 60.0% | Indistinguishable from v13 |
| v15 | 2026-12-08 18:38 | v14 + a table of prepared lines against Knight Vision (53 entries) | Replays; of 474 archived games only the 7 against Knight Vision reach an entry | 8 games (7 wins, 1 draw), none against Knight Vision | Replaced after 77 minutes |
| v16 | 2026-12-08 19:55 | v15 + 143 table moves for White: 1.d4 in every game and a line Knight Vision repeats | Two archived wins replayed move for move | 100 games, 63.5%; against Knight Vision 2 of 2 as White (both the stored game) and 0 of 2 as Black; other White games 29.5 of 48 against 31.9 expected | Indistinguishable from v14; live when development was concluded |
| v17 candidate | never uploaded | v16 or v15 + recognising Knight Vision as Black by its first-move time, then a stored line | Stored game end to end through the starter referee: 43 of 43 moves from the table, won in 87 plies; controls correct | — | Built and tested locally, never played |

Notes:

- **v12 to v16 were indistinguishable on the ladder**: the readings of v12, v13, v14 and v16 lie inside each other's intervals (v15 had 8 games) and are not distinguishable from v11's.
- Two local candidates reused version numbers and were never uploaded: a "v10" with a distilled opponent network (48.6% of 173 against v9) and a "v12" with the evaluation net of Section 4.9.
- Ladder pace was 7–10 games per hour in November (about 170 per day) and about 4.5 per hour in the last days. At the November pace an A/B on the ladder needed about two days per arm for ±30 Elo.

## 3. Components Supported by Evidence

| Component | Evidence | First live in |
|---|---|---|
| Search over a particle belief with network priors, instead of a network alone | Hybrid against the network alone 39.5/40; plain search against the network 29/40 | v2 |
| Larger observation network trained on all 262k archived games (128×10) | 58.1% of 400 against the same bot with a 64×6 network; policy top-1 44.2% | v2 |
| **Evaluation fitted to ladder game results** (`eval-v1`, linear, 49 features per side) | Held-out log loss 0.693 constant → 0.528 material → 0.512 + squares → 0.497 all; 72.8% of 151 at 180+2 against the then-live bot. The single largest gain of the project | v7 |
| Refit with our own bots' games added (`eval-v4`) | 54.5% of 400 against `eval-v1` | v9 |
| Risk-averse aggregation over particles (`aversion`) | 58.4% of 400 against c4 at 2, 59.9% at 4 | v7 |
| Transposition table with null-move and late-move reductions | 54.5% of 400 against c4 (the table alone: 51% of 95) | v7 |
| Network risk head as a flat score penalty, strict king rule | Head calibrated on held-out games (says 2–5% → 3.1% true, 20–40% → 27%, 95–100% → 99.6%); offline fatal choices 93 → 77 of 2000 decisions; in play 52.2% of 800, not significant by itself | v7 |
| Hand-written opponent model in the belief | Mean log weight of the true position −5.73 → −5.35 against strong teams; 56.2% of 400 in the mirror, level against v2 and Misty | v7 (replaced in v9) |
| `unaware=0.3` (the opponent may not have noticed an unseen move) | 56.1% of 400 against v7 (0.6: 50.5%); against the sparring partner, turning it off scores 32.7% ± 1.8 where the baseline has 37.6% ± 1.3 | v9 |
| Starting a third ply in thick fog (`deepen_fraction`) | In a replayed ladder loss depth 2 plays a queen blunder that depth 3 refuses; part of v8 (57.8% of 200 against v7) | v9 |
| **Learned opponent model** (`opp-a`: P(move given full position), fitted to ladder games) | Unseen moves of strong teams: uniform 2.721 nats, hand-written 2.524, network 1.95–1.97. In the belief (600 ladder games against 15 strong teams): mean log weight of the truth −5.29 → −4.12, truth lost 5.2% → 1.6%. Avoidable piece losses in strong teams' seats 14.1 → 10.9 per 1000 level moves. About +25 Elo over v8 locally | v9 |
| Removing the square prior from particle weights | Level-material pieces lost 113 → 101 on 238 unseen ladder games (lower in 98% of resamples); 53.8% ± 2.6% of 300 against v9; no difference on the ladder or in a clean replay of 216 ladder games (+0.0001, −0.0011..+0.0013) | v10 |
| Stockfish adviser on the belief | Both match marks met (Section 2); on the ladder own regret 3.77% → 2.95% per move (large errors when 2+ ahead 25 → 5 per 1000 in the first 114 games), no change in results (Section 5.5) | v12 |
| Set-up "triangle" | Removed a hole that cost 13 of v12's 150 Black games (1 point of 13) | v13 |
| Knight before the d-pawn | No queen given on d4 again; games where the rule fired scored 12 of 15 (10.5 expected) | v14 |
| Prepared line against a deterministic opponent, as White | 2 of 2 against Knight Vision, 16 of 16 own moves from the table both times (previous record against it: 1 point of 16) | v16 |

Inclusion in this table reflects the stated evidence, not a ladder gain: from the square-prior change downwards, no row changed the ladder result.

## 4. Negative Results and Closed Directions

Each entry states the hypothesis, the test bed, the mark where one was fixed in advance, the result, and the reason for closing the direction.

### 4.1 Risk heads, hang heads and caution terms (2026-11-19 to 2026-12-01)

Hypothesis: the bot loses pieces to attackers it does not see, and its belief underestimates that risk two- to threefold on precisely the moves the search selects (Section 5.3); the risk should therefore be priced into the choice of move. Every variant made the bot safer by some per-move measure, and none won more games.

| Variant | Test bed | Result | Observed side effect |
|---|---|---|---|
| Risk head blended with the particles' king-loss estimate (0.5) | Mirror, 400 games | 49.1% | Walk-ins 4.30 → 2.82 per 1000 moves, but failed hidden checks 16.3% → 19.9% |
| The same as a maximum of the two | Mirror | 46.6% | Hidden-check failures 24% against 14% |
| King-exposure weight of the evaluation ×3 | Mirror | 46% | |
| `caution` 0.25: hidden checking replies valued pessimistically | Mirror, 291 games | 46% | Hidden checks faced 36.1 → 21.7 per 1000 moves; failures once in check 14% → 23% |
| `caution` 0.12, switched off when probably in check | Mirror, 370 games | 46.5% | A candidate with it scored 48.2% of 400 against v2 |
| Hang head: network estimate of material a move leaves to be taken | Mirror, 86 games | 34/86 | Adds nothing to the belief either (held-out log loss 0.1205 → 0.1181) |
| Bonus for attacking enemy pieces from the fog | Mirror | 42–43% (43% of 108 at 0.3) | |
| More risk aversion: `aversion` 4, 6, or rising with the standing | Mirror | 48% (about 87 games); 50.2% of 246; 47% of 55 | At 6: 8.5 against 10.9 avoidable piece losses per 1000 level moves |
| Leaving repetitions (`repetition_draw=0.5`) | Against v9 | 45.2% of 259; only when ahead 48.6% of 106; with `aversion=6` 48.5% of 310 | Leaves three of four ladder draws it was aimed at |
| `expect`: expected value over the opponent model's replies | Against v9 | 50.4% of 247, 48.6% of 256, 49.8% of 248 | |
| `blind`: penalty for quiet unseen replies that newly attack a piece | Against v9, four settings | About 46.5% of 785 | Hidden attacks open against it in 8.0% / 6.3% of level positions (short / long range) against 13.2% / 9.5% for v9 |
| King-rule tolerance: 0.005 against the early default 0.03 (match); 0.01 against the shipped 0 (judge) | Mirror, 240 games; ladder-replay judge, 238 games | 52.3% ± 6.3%: no effect; the judge fails 0.01 (75 kings and 359 pieces against 73 and 367) | |
| `hang_aversion`: penalty on the belief's expected capture loss | Ladder replay with a clean judge; mirror | No net effect (leaves −2.3, wins −1.8 per 1000 level decisions); 45.9% of 61 | First looked like −30–40% piece-losing moves under a judge that shared its blind spot (Section 6) |
| `hang_possible`: what the belief holds possible, not likely | Clean mirror against v10; sparring partner, 120 games each | 49.0% ± 4.1% of 101; 31.2% ± 3.9% against v10's 32.9% ± 4.0%, paired −1.7% ± 4.9% | Hidden threats answered 87% → 93% against strong teams; leaves a piece 7.4 against 12.7 per 1000 |
| Fading the prior bonus with the standing (`prior_fade`) | Mirror, 160 games (stopped); re-pick from ladder decision tables | 52.8%; pieces lost when ahead 69.2 → 71.4 per 1000 | |
| Tempering or reweighting the belief | 1858 ladder decisions | Best exponent 0.9: −3.709 against −3.736; best reweighting +0.012 nats | The belief is not overconfident |

Reason for closure: caution costs more than it saves. Avoiding exposure forfeits as much as the hidden attacks take, both in mirror matches and against a punishing partner.

### 4.2 Evaluation variants in the linear family (2026-11-20 to 2026-11-22)

| Variant | Fit | Play | Reason for closure |
|---|---|---|---|
| `eval-v2`: 58 features, adding fog-specific counts (checks available by seen or unseen landing square, unseen attackers near the king, pieces attacked only by unseen men) | Slightly better (0.4965) | 38% against `eval-v1` (28/73) | Counts a searcher can cheaply inflate do not transfer |
| `eval-v3`: `eval-v1` + two such counts | — | 41% against `eval-v1` | Same |
| `eval-v5`, `eval-v6`: 62 features with loose-piece counts | No change in loss | 49.7%, 51.5%; `eval-v6` against the sparring partner 36.1% ± 1.9 (baseline 37.6% ± 1.3) | No effect |
| Hand-corrected fits (loose pieces ×3, far queen −40 cp) | — | Not adopted; no figure kept | |
| Fit on strong teams' games only | — | 49.8% of 242, 47.7% of 237 against v9 | No effect |
| The same linear model fitted to Stockfish scores instead of results (258k positions, depth 8) | Matches Stockfish better (correlation 0.933 against 0.909); pieces valued 1.7 times higher | 44.4% of 71, 42.0% of 75 against v10 | The fog-fitted evaluation knows things chess truth does not |
| Value network on the true position (four architectures) | Held-out log loss 0.4987–0.5077; the linear evaluation has 0.4958 | Not played | A fogged game's result is not more predictable than that |

### 4.3 Larger networks, alternative policies and value corrections

- **Larger observation networks.** 192×12 and 256×15 reach 45.3% policy top-1 against 44.2%; 192×12 scored 51.25% of 400 against 128×10. The network is limited by data, not capacity, and a larger one does not improve the belief.
- **Policy fitted to the top teams' moves only**: 49.3% of 153 and 47.3% of 149 against v9.
- **The network's own value head** adds nothing to the search's value: cross-validated log loss of the game result at level material is 0.686 with nothing, 0.606 with the search value, 0.631 with the network value, 0.606 with both, 0.598 with the true position (140 games, 6045 decisions; `analysis/fogvalue-2026-11-23`).
- **Learned correction of the search's value** (predict "true value minus search value" from what the bot knows): +0.002 of true value per decision at its best setting (+0.000..+0.005) once the truth was computed with the same evaluation as the search. A first reading that the search was 0.3+ too optimistic in 19–27% of decisions was an artefact of comparing two evaluations with different scales; on one scale it is 6.8% (`analysis/calib-2026-11-23`).

### 4.4 Time, depth and search allocation

| Test | Result |
|---|---|
| Double and half thinking time, 60-game mirrors (2026-11-18) | 33/60 and 36/60; an identical-against-identical control scored 33/60 on the same seeds |
| Time plan spending twice as much at 180+2 | 50% of 103 |
| Depth cap 5; depth cap 2 | No gain; clearly worse |
| 4000 search particles | 47.5% of 79 |
| Only the best 6 or 8 moves searched deeper | 43.5%; 48.9% of 90 |
| Mixing partial depths | 36% |
| Fewer particles searched whole (800, 400); fair-sample ordering of a cut-short depth | 53.8% of 211 and 56.6% of 114 on an overloaded machine, 49.2% of 60 clean; 50.0% of 70. The premise was wrong too: the true position is among the particles a cut depth used in 99% of decisions |
| Ladder-replay judge on thinking time (221 games, 9467 decisions): half, normal, double budget | Depth 3.9 / 4.5 / 5.1; pieces lost per 1000 at level material 19.06 / 18.90 / 18.11; kings equal |
| Hidden-threat benchmark at ×0.45, ×1, ×2.5 thinking time | 87–88% answered in all three |

Four times the time buys about 5% fewer lost pieces. The bot ends its ladder games with a median 76 s unused, and that time is worth almost nothing: pieces are lost to what the belief does not hold.

### 4.5 Opponent-model variants and guessing the opponent

| Variant | Offline | In the belief or in play | Reason for closure |
|---|---|---|---|
| Plain networks of 256 to 1024 units | 1.95–1.97 nats for every size | | Size is not the limit |
| Transformer over the 64 squares as teacher; distilled 512/512 student | 1.886 and 1.7865; student 1.909 | Belief unchanged (−4.16 against −4.12); candidate 48.6% of 173 against v9 | A better per-move number that neither the belief nor play credits |
| Extra inputs: previous two moves, attacked/guarded bits, recency weighting, pieces-only transformer | Nothing; worse (1.965, 1.969); 0.004; 1.994 | | |
| Telling the network which team is moving | 1.885; a wrong team costs three times what the right one gains (2.138 against 1.948 with none) | With the true team known the belief gains +0.37 (−4.15 → −3.78) | Needs the identity |
| Guessing the team from thinking times | Right 55% after three moves, 76% after eight to sixteen | Nothing gained on unseen moves (1.948) | Not reliable enough |
| Guessing the team from the belief's own evidence | Right team first 3% of the time in the first five moves, 18% after twenty | Belief worse with the mixture (−4.30); unchanged when used only at 80% confidence (−4.15) | A fogged opponent shows little of who it is |
| Inputs for what the opponent remembers of our pieces | 1.9698 → 1.8674 on the moves concerned | Given the exact memory: belief −4.134 → −4.109, threats answered 89% → 88% | Upper bound already negligible; play side not built |
| Larger or smaller belief than the shipped 40000 particles | | 20000 particles −4.17 (truth gone 2.7%), 80000 −4.11 (0.9%) | Small |
| Refit on games after 2026-11-20 (tested 2026-12-04) | Mark: +0.10 nats overall or +0.20 for teams making up a fifth of our games. Measured 1.961 → 2.051 (+0.09) on 61,853 unseen moves of 4,320 new games; the changed teams are 13.3% of our games | No refit | Mark not met. The team the model predicts best is the one we score worst against (1 of 16), so predicting moves is not what decides those games |

### 4.6 Hidden-information search (`solve`), two tests

Hypothesis: the search within a particle assumes that both sides see everything after the next move. For the best root moves this assumption is replaced by a three-ply game (own move, opponent's reply, own answer) in which each side must act identically in situations it cannot distinguish, solved by CFR+, following Obscuro (arXiv 2506.01242).

**Minimal version, 2026-11-21** (`analysis/solve-2026-11-21`). Marks: 55% of 400 against v9; a doubled-time version beats the normal one (over 52%); more hidden winning attacks open to us than to v9. Result: **46.4% ± 3.6% of 152** (+54 =33 −65), stopped there. Hidden winning attacks were open to the candidate in 11.6% (short range) / 8.0% (long range) of level positions against 15.7% / 6.3% for v9, and it lost 12 pieces to such attacks against v9's 10, so that mark was not met either; the time test was not run. Caveats: the machine was overloaded and about half of the solves were cut short (1379 of 2813). Offline the solve changed 19% of moves, and a full-information judge rated the changes neutral (median −4 cp, 53 of 66 within 50 cp).

**At full size, 2026-12-03** (`analysis/longshot-2026-12-02`). The first test had not been a fair one: the tree needed 1.7–1.9 s and received about 0.4 s, and the opponent was a mirror, which punishes nothing. A cheaper tree builder cut the cost tenfold. Test bed: the sparring partner, 1200 games per arm on the baseline's seeds, the solve's time given on top of the main search's. Mark: +3 points over the baseline (37.6% ± 1.3%).

| Arm | Score | Paired difference |
|---|---|---|
| Depth 0, 64 particles | 36.9% | −0.8% ± 1.7% |
| Depth 1, 64 particles | 39.0% | +1.4% ± 1.7% |
| Depth 1, 128 particles, 8 root moves | 38.7% | +1.0% ± 1.8% |

Closed: no arm reaches the mark even with free extra time, and doubling the game adds nothing. Who wins the first piece and how often it is converted are the baseline's. Rented machine: 3 h 04 min. For context, Misty (the Obscuro architecture) lost 21–79 to v9.

### 4.7 Learning from other teams' games: clones, openings, books (2026-11-22 to 2026-11-24)

| Hypothesis | Mark | Result | Reason for closure |
|---|---|---|---|
| Policy clone of Greek Gift, fine-tuned on its 325k decisions | 55% held-out top-1 | 48.4% against the base network's 47.5% (+0.9, 0.6..1.2); all of the gain in the first 20 plies | It varies its own play; nothing more to learn from 7k games |
| Policy clone of Knight Vision (deterministic at the time) | 65% overall, 60% at ply 20+ | 59.1% against 54.7% (+4.4, +4.1..+4.7); 53.8% at ply 20+ | Training loss falls while validation loss rises; at the time it was a deterministic search (about 5 s per move), not a policy a network can copy |
| Opening book from 72k games between strong teams | — | Lines differ by ±20–60 Elo, but the part that carries from one half of the teams to the other has a spread of 13–17 Elo | Worth 10–15 Elo at most |
| Exact simulation of opponents' openings while they have not seen us | A designed book beats ours by 5 first pieces per 100 | Our openings stay exact after our 3rd own move in 19% (White) / 9% (Black) of cases, after the 5th in 5% / 1%; the search collapsed onto one known queen trap | Window too short |
| That trap as White (queen to a4 behind c3 or c4) | — | In 677 archived games it took the king quickly from a few teams (Crimson Fog 50%, Next 56%) and never from seven others, among them Foggy Fischer, duck, Knight Vision and Farsight. White's score with it against the middle band of teams 62.8% (58.4% without), against the band above 54.3% (52.2%), against the band below nine points worse | No measurable leverage |
| Replaying archived wins as a book over our own observation histories | — | +0.001 to +0.004 of score per game on 17,267 held-out seats (second split: +0.002 to +0.015) | Only Knight Vision repeats itself (0.956 at plies 8–19, 0.993 at 20–39 over 43,660 games), and histories rarely recur past ply 20 |
| A model of the errors an opponent makes given what it knows, to pick moves that induce them | Offline go/no-go | Held-out log loss 1.909 → 1.855; even with the true board known, picking for induced error raises the opponents' give-away ×1.28 (1.20..1.40), and the plain opponent network does as well (×1.26) | A few centipawns per decision at best |
| Being less predictable, or hiding more | — | Opponents track our pieces worse (−4.55) than we track theirs (−3.90); Greek Gift is not harder to track than others | Not what separates teams |

The two clone figures are inflated by a data overlap discovered later (Section 6); both missed their marks regardless.

### 4.8 Search-free self-play reinforcement learning, two rounds (2026-11-25 to 2026-11-28)

Question: with a corrected set-up, does PPO self-play raise the network-only policy against an opponent it never trains against? (An earlier PPO line had reached 99.75% against its own pool and 52% against a held-out bot.) Start: the imitation network. Training opponents: itself 40%, its snapshots 20%, the frozen imitation network 10%, a "punisher" 30%; a critic that sees the full board in training; a 0.05 × KL pull to the imitation policy. Judge: v10 at a fixed 1 s per move, never a training opponent. Protocols and results: `analysis/rl-2026-11-24`, `analysis/rl-2026-11-25`.

| Question | Mark fixed beforehand | Result | Verdict |
|---|---|---|---|
| Round 1: does training move the policy? | Last snapshot at least +100 Elo over the start, and above the snapshot judged before it | 16.0% ± 1.6% → 34.1% ± 2.1% of 400: +174 ± 26 Elo | Pass, with a weak second clause |
| Round 2a: does the trained policy help as the search bot's move prior? | Helps at 54% or more, hurts at 46% or less | 48.1% ± 1.7% of 600 (+225 =127 −248), −13 ± 12 Elo | No measurable effect |
| Round 2b: does a moving anchor lift the plateau? | Slope of at least +20 Elo per hour, two standard errors above zero | −19.0 ± 7.1 Elo per hour over 16 snapshots (3600 games) | Fail |

Interpretation. The gain of round 1 is real, but "still rising" was decided by two snapshots five updates apart; pooled, the snapshots after the first hour stand at 32.2% ± 1.1% of 1400 games (+159 ± 23 over the start) with a slope of 0 ± 17 Elo per hour. So: about +160 Elo within an hour, then level. With the anchor moving, the policy left the neighbourhood of the imitation policy, kept gaining on every training opponent, and lost against the judge (35.1% ± 1.3% in the first hour, 30.7% ± 1.0% in the last). The network alone stays 110–140 Elo under v10 at 1 s per move. Closed for the ladder: not through the search (2a) and not past it (2b). Each training run was 2.5 h (3.53M and 3.42M games); rented machine 3 h 08 min and 3 h 59 min.

Limits of the closure: training with the search bot in the loop was not tried. And the independent review pointed out that Knight Vision's version 37 moves in a median 0.24 s (its predecessor took about 5 s) and stayed among the strongest teams, so a policy that hardly searches can be strong here; what was closed is this set-up.

### 4.9 Evaluation net (2026-12-01)

Hypothesis: since the linear evaluation was the largest lever and depth is not binding, nodes are better spent on a small integer network added to the linear evaluation (`analysis/evalnet-2026-12-01`). A preliminary test indicated that chess knowledge absent from the evaluation does predict Fog-of-War results: log loss of the result 0.4781 with `eval-v4`, 0.4725 with Stockfish depth 8, 0.4636 with both (gain +0.0145, 95% +0.011..+0.018). Because fitting the evaluation *to* Stockfish had made play worse (4.2), Stockfish entered only as a second training output.

| Step | Mark | Result |
|---|---|---|
| Static fit, held-out games | 0.006 of log loss | 0.008–0.011 (fits on results alone memorise the games and gain only 0.003–0.006) |
| Speed | — | With the net the search runs at 39–60% of its nodes a second, depending on the net's size; at more than 1000 particles the bot searches 2 plies where v10 searches 3 |
| Mirror against v10: net at every node | — | 48.0% ± 2.2% of 600 |
| Net skipped far outside the search window | — | 50.4% ± 1.9% of 1200 |
| Smaller net, only for beliefs up to 400 particles | — | 52.2% ± 2.3% of 608 (stopped) |
| Ladder-replay judge, 264 games, 11,436 decisions | Fewer pieces lost at level material than live in 90% of resamples, no more kings | Live 18.74 per 1000; the three net settings 19.40, 18.87, 19.40 (lower than live in 21%, 36%, 13% of resamples): all fail |

Closed in this form: a real static gain that neither self-play nor the judge credits. 87% of the match games were decided by who won the first piece, and the net did not change who did. The static figures are not independent held-out numbers (Section 6). Rented machine: 5 h 15 min. The package was not uploaded.

### 4.10 Conversion fixes (2026-12-01)

Observation: the bot wins the first piece as often as clearly stronger teams and converts it less often (75.7% against 81–96% in archive games; see Section 5.4 for the eventual explanation). When ahead, its values saturate (median +0.96), and many piece-losing picks are ties decided by the prior bonus. Marks: when ahead, pieces lost lower than live in 90% of game resamples on the ladder-replay judge, kings no worse, self-play at least 50%. The sparring partner was the test bed because self-play cannot show a leak both sides share: v10 scores 37.6% ± 1.3% of 1200 against it, converts 74.3% where the partner converts 89.1%, and loses material when ahead as on the ladder (11.6 points per 100 moves against 12.8).

| Change | Against the partner (baseline 37.6% ± 1.3) | Elsewhere |
|---|---|---|
| Value squashing centred on the standing | 34.0% ± 2.0, conversion 66.9% | Ladder replay: picks a piece or more below the best when ahead 68.6 → 58.0 per 1000 (lower in 98% of resamples); self-play 48.5% ± 2.5% of 271 |
| Caution only when materially ahead | 36.3% ± 1.1 (1200 games), conversion 68.8% | Self-play 48.7% ± 2.6% of 264 |
| Reward for moves that reveal more (`scout`) | 30.8% ± 2.3 | |
| The opponent always notices our move | 32.7% ± 1.8 | |
| Flatter belief | 37.6% ± 2.0 | |
| Evaluation with loose-piece counts | 36.1% ± 1.9 | |
| Far-half pieces 40 cp cheaper; early queen 80 cp cheaper | 34.5% ± 1.8; 36.8% ± 1.9 | |
| Unseen lines into a king priced at 20 / 40 cp per square | 37.3% ± 2.2 / 35.0% ± 2.2 | Hidden checks faced unchanged |
| Prior bonus faded | Not played | Re-pick from ladder tables: no fewer pieces lost |

Runs other than the baseline and the caution run were cut at about 520 games (`scout` at 403). Nothing passed; no version was built. A cautious bot walked into fewer covered squares and had twice as many pieces taken where they stood. Rented machine: 5 h 41 min.

### 4.11 King study and the piece-up band (2026-12-02)

Two archive studies on the laptop (scripts in `analysis/target2000-2026-11-28` and `analysis/evalnet-2026-12-01`), each ending a line of thought.

- **Greek Gift has no king technique to copy.** Its low rate of hidden checks faced is a material effect. Hidden checks faced per 100 plies when behind 2+ / level / ahead 2+: Greek Gift 4.60 / 0.51 / 0.37, seven other strong teams 4.2–5.6 / 0.50–0.74 / 0.40–0.73, we 5.11 / 0.95 / 1.46. Greek Gift is behind in 5.5% of its plies, we in 20.6%. Of the 177 kings we lost at once to a hidden check, 152 fell when already 2+ behind.
- **Conversion is a strength effect, not a leak.** Like for like in our own 888 ladder games, the side with a fresh lead of 2–4 scores, when it is us / when it is the opponent, 80.0% / 74.6% against the lowest of four opponent bands, 66.8% / 70.5% against the second, 58.4% / 78.8% against the third, 46.9% / 95.5% against the top band. Against the third band we have the first lead more often (142 to 127) and still score 46%.
- **Ruled out by measurement:** refusing free pieces (62.7% taken against 63.4%), draws by repetition while ahead (2.8% of games), king-rule overrides (9 of 52 large errors), belief collapse when ahead (the truth is among the particles in 99.9% of decisions), thinking time.
- Itemised, the fixable gaps added up to about 5% of score if all were fixed in full, and none could be resolved by a test bed with ±1.3% at 1200 games.

One of this study's claims was later corrected: "our full-information accuracy is no worse than our opponents' in any band" had used our own evaluation as the judge. By Stockfish depth 10 on the true board, when 2–4 ahead we lost 5.63% of win probability per move against the opponents' 3.42% in the same games (difference +0.93..+3.42). That finding led to the adviser.

### 4.12 Truth head as a second adviser (2026-12-04)

Hypothesis: the adviser rates moves on the belief's heaviest particles and cannot help where the belief gives the true position under 1% (a third of test decisions). The proposed remedy was a head of the observation network trained to predict, from the observation alone, Stockfish's true-board value of every legal move, blended with the adviser (`analysis/train-2026-12-04`). Training: 19,200 archived games, 1,806,173 positions, every move labelled at depth 8. Test: the adviser's offline test decisions from ladder games played after every model's training cut-off.

- **Marks:** a match only if the head removes net 25% or more of v12's remaining large errors with new ones at most half of those fixed; closed under 15%.
- **Result:** blended, net **+0%** (20 fixed, 20 new); the head alone among the candidates −62%, its best of all legal moves −54%. Closed without a match. Rented machine: 57 minutes.
- **Why:** the adviser's value of a candidate is 0.038 off the judge (rank agreement +0.54), the head's 0.082 (+0.18). Where the belief gives the truth under 1%: 0.059 against 0.092.
- **Post-mortem:** the head's error has nothing to do with the fog. It is 0.084 where the board is fully known (adviser 0.012) and 0.097 where the truth has under 0.1% of the belief. It fails at calculating, not at guessing hidden men, and not for lack of data (training error 0.0735, held out 0.0761). This was the third "observation → move value" head after the risk and hang heads.
- **Ceiling of the better-divided form** (learning for the belief only, the engine for the calculation): raising the truth's weight by one nat, about what the learned opponent model had added, would take the adviser stage from 2.83% to 2.61% loss per move and large errors down 10%, a quarter of the adviser's own gain.

### 4.13 The walk-in family (2026-12-05)

The truth ruler located Greek Gift's edge in captures the mover cannot check (Section 5.5). Four inexpensive remedies were measured against the required threshold on existing data and discarded before anything was built:

| Hypothesis | Finding |
|---|---|
| Veto risky captures with the network's `danger` head | Even in the head's top bin only 16% of risky captures are walk-ins, the capture is the true best move in 54%, and it loses 5.9% per move against 6.2% for the best move elsewhere |
| Refuse a capture when the head's cover probability makes expected material negative | Flags 511 of 968 captures by a dearer man, 475 of them fine: covered is not lost |
| Reweight the belief to the head's marginals | The belief is already the better guesser of hidden cover: log loss 0.195, AUC 0.963 against 0.258, 0.926; where they disagree the belief is right 92% of the time |
| Choose the adviser's particles differently | Its 16 heaviest are not a biased view of cover (0.780 against 0.774) |

What remains is knowing a cover nobody has shown, worth about 0.1% per move, and the bot's errors sit where its calibrated belief is thin. With the terms of 4.1 the family is closed.

### 4.14 Late opening work (2026-12-06 to 2026-12-09)

- **Queen guard alone** (the adviser is not asked about an early queen move onto a square attacked in 15% or more of the belief). The adviser had been turning the search's move into `4.Qxd4` in `1.e4 c5 2.Nc3 Nc6 3.d4 cxd4`, losing the queen to an unseen knight (four games, 0 points, in v13). With the guard the bot plays `4.Nge2` and loses a knight for a pawn instead: about the same score. A first estimate of +4–5 rating points was unfounded. It shipped only together with "knight before the d-pawn" (v14), which removes the position; v14 = v13 on the ladder.
- **Repetition draws when ahead.** 41 draws in 532 games, 13 of them two or more pawns ahead. Converting all of them is under +1% of score. A rule was written and unit-tested, never played.
- **Prepared lines against a deterministic opponent, as Black** (v15). Knight Vision's version 37 repeats its move in 1082 of 1082 decisions once its whole history recurs after ply 20, and had beaten us 15 times in 16 games. The table stored our moves and the true position for one line it had played against us four times of four. On the ladder the line never came: Knight Vision's second move after `1.d4 c6` shifted (`2.e4` in 47% of games before, 2 of its last 9), and both Black games were lost outside the table. A local test also showed the risk: against a stand-in whose hidden reply gave the same view, a stored position was wrong and cost a piece. The mechanism is only as good as the opponent's repetition.
- **1.d4 in every White game to reach one opponent's losing line** (v16). After `1.d4` Knight Vision walked into a line in which other teams' Whites scored 33.5 of 36, with probability 0.78. Mark fixed at 68 games: recommend the 1.e4 base if the shortfall of the other White games exceeds the points won from Knight Vision. At 100 games: +1.9 points from Knight Vision (2 of 2), White elsewhere 29.5 of 48 against 31.9 expected (−2.4, standard deviation 2.9). The mark was met by half a point, which is no measured difference; the work was frozen that day with v16 live.
- **Recognising an opponent by its first-move time** (v17, never played). As Black the first view is the same against everyone, but the time the bot sits frozen before its first turn is the opponent's first-move time plus the arena's switching. Knight Vision's first move took 0.18–0.44 s in 347 of 348 games; of our 331 Black games since 2026-12-03 only 24 fell in that range (Knight Vision 11, four other teams 13). In the window the table plays `1...e5` and a line in which another team had won one identical 87-ply game 13 times of 13. Tested end to end locally. Left open: the arena's switching overhead was never measured, and 0.10–0.30 s of it would put the teams that move in milliseconds into the window.

## 5. Diagnostic Analyses

### 5.1 Factors that separate teams on the ladder

From 13.8k archived games (2026-11-17): 92% of games end with a king left capturable, 62% of those by not getting out of a check and 38% by moving into an attack.

| Team (read 2026-11-20; king figures over the last 300 games each) | King lost per 1000 own moves | Pieces lost without compensation per 1000 own moves |
|---|---|---|
| Greek Gift | 1.50 | 15.2 |
| Strongly Invisible | 5.2 | 15.0 |
| Knight Vision | 6.8 | 20.7 |
| Decent Chess Bot | 5.9 | 22.3 |
| Farsight | 6.9 | 27.2 |
| IAmAVirus | 10.2 | 36.2 |
| Fogbreakers | 20.7 | 61.4 |
| Preface v2 on the ladder | 11.6 | 24.2 |

About 90% of our lost pieces went to an attacker the bot had not seen, most by moving the piece onto the attacked square. At the fatal move the bot's own value was already about −0.97: the value collapses earlier, when material goes. Material profiles, vision (every team sees 11–15% of the enemy's men), activity and the number of unguarded pieces do not differ between us and the top teams; exposure does. At level material a hidden winning attack by a bishop, rook or queen was open to a strong team in 8.4% of its positions against us and to us in 2.3% against them.

### 5.2 The first piece won

- Across the field the side that is first a piece up scores 91–93%; two pieces, 97–99%.
- v9, 130 ladder games: we first 62 of 64, they first 4 of 38, nobody 20.5 of 28. Those 38 games held 34 of the 43.5 points lost.
- v12–v14, 472 games: with a settled lead of 3+ at any point 91.8% of 239 games, without one 26.4% of 233 (171.5 of 191 lost points). 150 of 171 lost kings fell when already 3+ down.
- How the first piece went in those 38 games: moved or captured onto a square an unseen piece covered 19, left a newly attacked piece standing 14, standing attack 5. In the 11 cases where the belief had put the loss under 20%, the true position was in the belief every time, at about 1% weight: diffuse, not missing.

### 5.3 Underestimation of risk on the selected moves

Against ladder teams the belief is calibrated on average (true/said 1.10 on other teams' moves). On the moves our search picks it is two to three times off: where it gave the reply a 14% chance of winning a piece the truth was 23%, 28% → 48%, 3.5% → 11%. This is a selection effect: the search picks the moves about which the belief errs in our favour. Risk-averse aggregation mitigates it; nothing eliminated it.

### 5.4 Conversion of a lead as a function of strength

Archive games between teams above a rating floor (2026-11-10 to 11-20) and v10's 940 ladder games against such teams:

| Team | First a piece up | Score then | Score when the other side is |
|---|---|---|---|
| Greek Gift | 67.5% | 96.2% | 59.9% |
| Strongly Invisible | 50.4% | 90.3% | 31.1% |
| Farsight | 53.9% | 85.9% | 30.7% |
| Team 319 | 50.4% | 81.6% | 30.4% |
| duck | 49.2% | 80.9% | 28.7% |
| Preface v10 | 48.6% | 75.7% | 22.3% |

This table motivated the conversion work of 4.10. The like-for-like comparison of 4.11 showed that it overstated the gap (the archive was a week older and the field weaker) and that conversion follows the rating difference.

### 5.5 The truth ruler: regret on the true board

Data: every legal move of 19,200 November games and of 2,326 games from 2026-12-02 to 12-04, plus our own v11 and v12 games, valued by Stockfish at depth 8 on the true board (`analysis/train-2026-12-04`). These sets include our own games and are for measuring only.

| Team (in order of net) | Own regret per move | Opponents' regret against it | Net per move |
|---|---|---|---|
| Greek Gift | 2.96% (2.72..3.26) | 3.48% | +0.52% (+0.41..+0.62) |
| Foggy Fischer | 3.34% | 3.79% | +0.45% |
| Farsight | 2.98% | 3.34% | +0.36% |
| Knight Vision | 4.67% (4.30..5.05) | 5.00% | +0.33% |
| duck | 3.41% | 3.67% | +0.26% |
| Team 319 | 2.72% | 2.91% | +0.19% |
| Preface v11 | 3.76% (3.35..4.15) | 3.82% | +0.07% (−0.08..+0.23) |
| All moves in the set | 3.42% | | |

- **Rating does not follow a team's own regret** (correlation −0.08 over 30 teams); **it follows the net** (+0.89). About 0.1% of net per move is 60–70 rating points. Knight Vision loses the most of all 30 teams and stayed among the strongest because opponents lose still more against it.
- **45% of all regret is a miss**: value just offered by the other side and not collected. 40–53% of a team's regret is forgiven by the reply. A blunder the other side cannot see costs nothing.
- **v12 on the ruler** (354 of our games: v11 174, v12 180): own regret 3.77% → 2.95%, opponents' against us 3.96% → 3.18%, net +0.20% → +0.23%, difference +0.04% (−0.18..+0.24). The adviser halved the errors that are out of the opponent's sight (34.8 → 18.7 per 1000 moves in the first pass) and left the ones in sight (21.0 → 18.1). Against strong teams our fresh errors fell from 2.34% to 1.88% per move and what we paid for them did not (0.52% → 0.60%). A first pass at 114 games had read the net difference as +0.11% and quiet walk-ins as down to Greek Gift's level; neither held at 180 games.
- **What goes with rating across 30 teams:** fresh errors opponents make against a team +0.67, the share of offers it returns −0.53, the share of its own regret forgiven +0.45, its own regret −0.05. In-sight errors opponents make against a team: +0.76.
- **Where Greek Gift's edge is.** Whether an error in sight gets taken depends on the exchange, not on who replies: 3–5% are given back when the taker is cheaper than the man taken, 50% when it is dearer and the man is not covered, because the replier cannot check. Greek Gift has the most hidden "mines" open of any team (5.5 per position) and steps on the fewest (7.1 per 1000 moves; the field 10–22; v11 about 14). On captures of a cheaper man with no cover in view it takes 78% of the must-takes and pays 0.134% per move in declined must-takes plus mines stepped on; the other top teams 73% and 0.182%; v11 61–66% and about 0.255%; v12 69% and 0.244%. It takes more good captures and steps on fewer bad ones. An earlier reading from seat replays (2026-11-22), "it does not know more than we do, it risks less", is superseded by this.

### 5.6 Overestimation of strength by local mirror matches

- v2 had beaten Misty, both language-model opponents and its mirror; its first ladder games showed a much weaker bot than those results suggested.
- A mirror opponent is a model of ourselves. Against our own bot the chance "my king is attacked now" was understated tenfold (said 3%, true 25%); on the ladder it was calibrated (3.4% against 4%). Mirror play preferred a check weight in the opponent model that made the belief see checks ladder teams do not give.
- Local opponents do not attack from the fog as strong teams do: a hidden long-range attack cost v9 about 0.05 pieces per game in the mirror and about 0.2 against strong teams.
- Both sides of a mirror share a leak, so it does not show as a score: conversion was 81% for either side in self-play.
- Gains shrank on the way out. Hand-written opponent model: +6 points in the mirror, level against v2 and Misty. v10: 53.8% against v9, −22 ± 37 Elo on the ladder. v12: 56.2% against v10 and +5.9 against the sparring partner, −20 Elo (−76..+31) on the ladder.
- The sparring partner reproduced the ladder's first-piece profile and material losses when ahead, but it was never calibrated against the ladder with an older ladder version, and like the offline judges it pays for removing errors that ladder opponents do not collect. Ladder opponents take about a third of what a true-board judge says is there.

### 5.7 Measurement noise

- **Sixty-game matches resolve nothing under about 15%.** Four early mirror "results" of 55–60% were slot effects: all matches shared the same seeds, and identical bots scored 33/60 on those seeds and 23/60 on fresh ones. On the rented machine an identical-against-identical control gave 98.5/200.
- **Repeated games.** Two deterministic search bots replay games: one match of 122 games held 41 distinct games, one of them 55 times, and its raw score (60%) was the opposite of its score over distinct games (27%). Hence paired book openings and a count of distinct games.
- **Clusters.** A booked mirror of 600 pairs over 87 opening lines is about 90 clusters, not 1200 games: ±3.2% clustered against ±2.4% naive.
- **CPU contention.** With several jobs at once the belief update took 2.3–3.4 s instead of 0.3 s and the search received a panic budget, so settings that save compute looked good (53.8% and 56.6% became 49.2% clean). One match at a time; check belief time and depth mix in the logs before believing a score.
- **Sparring bed:** ±1.3% at 1200 games; arms cut at about 520 games cannot see effects of 4% or less.
- **The ladder:** the interval of a reading is about ±85 Elo at 60 games. v14 stood at 49.2% after 60 games and scored 76% in the next 40; v13 stood at 73.8% after 42 games on a soft schedule and read 62.9% at 124. The displayed rating trails true strength by about 90 games and wanders about ±25 around it (simulated standard deviation 24.9).
- **Judges have floors too:** ±0.5 pieces per 1000 on the ladder-replay judge between identical settings; up to 70 Elo between 200-game readings of neighbouring RL snapshots.
- **Pilot effects shrink.** The adviser's pilot (about 50 games) showed large errors down 52% and 58%; at full size (758 games, 13,465 decisions) the same arm showed 18% and 16%.
- **Sampling.** The newest archive shards held 12,000 consecutive games of one pairing; "the latest N games" was a sample of one opponent. Cap games per pair of teams.
- **Replay fidelity.** A replay of a ladder decision reproduced the server's move only at the right clock value (176 s; at 172 s the search was a ply shallower and chose another move). Compare a replay's log lines with the server's before trusting it.

## 6. Methodological Lessons

1. **Fix the mark before the experiment, on the right quantity.** Marks closed the truth head without a match, the opponent-model refit after one data chunk, and the full-size hidden-information search after three arms. They also exposed weak marks: the first RL mark passed on two snapshots five updates apart, so the next one was a slope over all snapshots. And a mark is only as good as the test bed: the adviser met both match marks and the ladder showed nothing.
2. **Held-out sets must be isolated from the base model's training onward.** An audit on 2026-12-03 of the saved experiment records against the raw game records found that 62.48% of the evaluation net's validation rows (21,183 games) were in the frozen `eval-v4` baseline's training set, and that the inherited base network had seen 448 of 831 (Greek Gift) and 2,314 of 2,850 (Knight Vision) clone test games, with 7 and 111 test games duplicating fine-tune games under other ids. None of the three lines shipped and all were closed on play results or missed marks, so the closures stand; the offline figures quoted for them in 4.7 and 4.9 are not independent. Since then: fix the split first, deduplicate by move sequence rather than game id, prefer test games played after every model's cut-off, and put the date check into the script.
3. **The judge must be independent of the candidate.** Our own evaluation as judge said our moves were as accurate as our opponents'; Stockfish said they were not (4.11). A one-move capture count shared a blind spot with the term it judged and showed a 30–40% improvement that a clean count reduced to no net effect; the same happened with "caution when ahead" (79 → 21 by the one-move count, 68.6 → 72.2 by a search of the true board). When selector and judge are the same engine, count large errors, not small differences.
4. **Controls.** Identical-against-identical before anything else; a seed base per match or a same-seed control; paired openings; errors clustered by opening line; a control arm that isolates the claimed cause (our own search on the adviser's 16 particles changed nothing, so the gain was the engine's).
5. **Set the bar before building.** Before a day of building a learned part, compute the incumbent's error on the same target in the same slice from rows already on disk, list the sub-jobs the new part must do, and bound the gain with an oracle. For the truth head all three took minutes and came after the build.
6. **Measure both halves.** Judge a candidate by its own regret and by the opponents' regret against it on real games. An offline cut of our own errors is not yet a gain.
7. **Compare like for like.** Us against our opponents in the same games, or two versions against the same opponent versions, not against archive teams of another week.
8. **Before calling a guard a gain, look at what the bot plays instead** (the queen guard of 4.14).
9. **Report small steps as small, and change the method when gains shrink.** A day of option tuning produced validated settings worth a few percent each; reframing around the measured bottleneck (the belief's guess of hidden moves) produced more within hours. A run of nulls was a reason to widen the search for ideas with inexpensive go/no-go tests, not to accumulate further settings.

## 7. Open Questions

Only directions named in the project records are listed; for none is there evidence of an improvement of the size the project's target required.

- **Who wins the first piece between plies 10 and 40.** Named as the question to work on if the ladder had run on.
- **Learning for the belief only**, with the engine doing the calculation: bounded at about a quarter of the adviser's gain per nat of truth weight (4.12). The opponent model concentrates the belief far less when the opponent is ahead (lift on the truth 6–8 against 72–97 at level), estimated at 10–20 Elo at most.
- **Knowing hidden cover on captures**: about 0.11% of net per move to Greek Gift on that one decision (5.5); no rule on the present belief gets it.
- **Reinforcement learning with the search bot in the loop** (as opponent or teacher): not tried. Also untried: the trained policy as the main picker with the search as a veto.
- **Calibrating the sparring bed against the ladder** with an older ladder version, and cheap untested arms against it (always-on `hang_possible`, `blind`, `aversion=5`).
- **Adviser settings**: 12 moves × 32 particles × 20000 nodes looked slightly better offline and was never played.
- **Off-policy positions in the evaluation-net fit**: the untried repair, expected small.
- **The v17 mechanism**: measure the arena's switching overhead from a preflight log before any use.
- **Small items**: the repetition rule when ahead (written, never played); the king when ahead (hidden checks faced 1.84 times what the same opponents gave others, about 1% of score).

## Appendix A: Analysis Scripts by Folder

| Folder under `analysis/` | Contents |
|---|---|
| `sprint-2026-11-20`, `sprint-2026-11-21` | First sprint: belief scoring, seat metrics, threat benchmark, first-piece analysis, ladder-replay judge |
| `solve-2026-11-21`, `longshot-2026-12-02` | Hidden-information search, both tests |
| `leader-2026-11-22`, `spar-2026-11-22`, `openings-2026-11-22`, `eval-sf-2026-11-22` | Greek Gift seat replays, clean piece-loss judge, sparring partner, opening study, Stockfish-fitted evaluation |
| `induce-2026-11-23`, `calib-2026-11-23`, `clone-2026-11-23`, `crossing-2026-11-23`, `fogvalue-2026-11-23`, `repeat-2026-11-23` | The direction round of 4.3 and 4.7 |
| `rl-2026-11-24`, `rl-2026-11-25` | RL protocols and results |
| `target2000-2026-11-28` | Analysis of the gap to the stronger teams, Black set-up, king and piece-up studies |
| `evalnet-2026-12-01` | Evaluation net, conversion work |
| `scientist-2026-12-03`, `enginebelief-2026-12-03` | Independent review, Stockfish adviser |
| `train-2026-12-04` | Truth head, opponent-model age, truth ruler, set-up trap, readings of v12–v14 |
| `handover-2026-12-08`, `last-2026-12-08` | Prepared lines, v15–v17 |

## Appendix B: Rented-Machine Time

Sessions with a recorded length: 2026-11-25 3 h 08 min; 2026-11-26 and 11-28 3 h 59 min together; 2026-12-01 5 h 15 min and 5 h 41 min; 2026-12-03 3 h 04 min; 2026-12-03/04 2 h 20 min; 2026-12-04 57 min and 10 min. Also used, without a total in the records: the first sprint (2026-11-19 to 2026-11-21), about one hour on 2026-11-24, and a run on 2026-11-30 (20:33 to 23:37).
