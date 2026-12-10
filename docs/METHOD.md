# How the bot chooses a move

This document describes the final ladder version of the bot (team "Preface", ladder version v16): what happens between an observation arriving and a move being sent, why each part is there, and where it lives in the code. It describes mechanisms only. The experiments behind each choice, and the results, are in [RESEARCH_LOG.md](RESEARCH_LOG.md).

The bot is started by the `run.sh` of its package with this command (one line, wrapped here; the seed is drawn afresh for every game):

```
python3 -u -m sprint.bot.hybrid_bot --checkpoint model.pt --seed <random> --variety 6
    --option aversion=3.0 --option belief_particles=40000 --option deepen_fraction=0.15
    --option engine_aversion=3.0 --option engine_nodes=5000 --option engine_share=0.15 --option engine_veto=0.03
    --option late_reduction=1 --option loss_tolerance=0 --option null_reduction=2 --option partial_second=1
    --option prior_bonus=0.15 --option prior_check_weight=0.4 --option prior_eval_strength=0.75
    --option prior_floor=0.05 --option prior_threads=4 --option risk_rule=2 --option risk_strength=1
    --option time_base=1.2 --option time_cap=12 --option time_share=0.05 --option tt_megabytes=64
    --option unaware=0.3 --eval-weights eval.json --guide weight_strength=0.0 --repertoire triangle
    --opponent-net opp.bin --engine stockfish/src/stockfish
```

Beside it lie `model.pt` (FogNet, section 6), `opp.bin` (the learned opponent model, section 3), `eval.json` (the tuned evaluation, section 5), `sprint/bot/prepared.json` (the prepared table, section 9) and the sources of Stockfish 16, compiled on the arena host (section 7). `tools/package_v16.sh` builds this package from the tree and the files in `models/v16/`.

## 1. The game and the arena

Fog-of-War chess as the course referee plays it (`starter/README.md`, `starter/referee.py`):

- A player sees its own pieces and the destination squares of all its moves; every other square is unknown. An enemy piece that blocks a pawn's advance stays hidden.
- There is no check rule. Moves are pseudo-legal chess moves, and castling is allowed out of, through and into attack. A move that leaves the mover's own king capturable loses at once; a king that is merely attacked gets its owner's next turn to escape. A side with no move loses.
- Threefold repetition and 100 plies without a capture or pawn move are draws; so is a game of 1,000 plies.
- Before every ply both players receive a 64-character observation (a1 to h8; `?` is unseen). Only the mover then receives its remaining time and must answer `move <uci>`. Any other line on stdout, an illegal move, a crash or an expired clock loses the game.

The arena's limits shape the design:

| Limit | Value |
| --- | --- |
| Time control | 180 s + 2 s per move |
| Thinking on the opponent's time | none: the whole process is frozen between its own moves |
| CPU | 2 physical cores (4 hardware threads), no GPU |
| Memory | 4 GiB |
| Start-up | 15 s before `ready`, outside the game clock |
| Build | 5 minutes, no network; package at most 128 MiB zipped, 512 MiB expanded |

Two consequences run through everything below. The bot cannot use the opponent's turn, so the belief update for both observations that precede a clock prompt is paid from its own clock. And a network that fits two CPU cores is small, so it supplies priors to a search rather than playing by itself.

## 2. Pipeline overview

```
 referee: observation (every ply)                 clock prompt (our turn)
        |                                               |
        v                                               v
 ObservationTracker, LiveEncoder  ---------------> FogNet, one forward pass
 (legal moves, network inputs)                       policy + promo -> prior over our moves
        |                                            belief         -> square prior (thinning)
        | observations held back                     check          -> P(our king is attacked now)
        | until the clock prompt                     risk           -> P(move loses the king)
        v                                               |
 Belief: particle filter over the true position  <------+
 (up to 40,000 weighted positions)               <------ opponent model P(move | position), opp.bin
        |
        |   [prepared table: belief replaced by a stored position when the trail key matches]
        v
 Search: up to 2,000 particles x our moves, alpha-beta inside each particle,
         tuned evaluation at the leaves; risk-averse mean, loss rule, prior bonus, risk penalty
        |
        v
 the search's move and its table of rated moves
        |
        +-- set-up "triangle" (Black, first 8 moves)        -> the set-up's move, if near enough
        +-- variety (first 6 moves)                         -> a random near-equal move
        +-- engine adviser (Stockfish on 16 particles)      -> may overrule; queen guard on its candidates
        +-- knight before pawn (first 8 moves)              -> a knight move ahead of an unsupported pawn step
        +-- prepared move (trail key in the table)          -> overrides all of the above
        v
 legality check against the bot's own tracker -> fallback if needed -> "move e2e4"
```

The Python side (`sprint/bot/`) owns the protocol, the network, the opening rules, the adviser and the prepared table. The belief and the search are a C++ library (`sprint/search/`, on the rules engine `sprint/engine/`) reached through a C interface (`capi.cpp`, `fowsearch.h`) and a ctypes wrapper (`pywrap.py`).

`SearchPlayer.choose` in `sprint/bot/search_bot.py` is the one place where the stages are put in order; `HybridPlayer` in `sprint/bot/hybrid_bot.py` adds the network to it.

## 3. The belief

### 3.1 Particles and the exact filter they approximate

The belief (`sprint/search/belief.hpp`, `belief.cpp`) is a set of particles. A particle is a complete position (placement, side to move, castling rights, en-passant square) with a weight; together they say which true positions are consistent with everything the bot has seen and how likely each is. The filter is fed every observation in order and every move the bot sent:

- **Our ply.** Our move is applied to every particle. A particle is dropped if the move is not pseudo-legal there, if the position after it would show us something other than the observation we received, or if the referee would have ended the game there (the opponent could take our king, or has no move).
- **Their ply.** Every particle is replaced by all its pseudo-legal successors, each weighted by `parent weight * P(move | parent)` from the opponent model. Successors are dropped if they do not reproduce the new observation or if the game would have ended. Cheap necessary conditions (the square left must be empty if we see it, exactly the piece we are missing must have been captured) are tested before a position is copied.

"The game went on" is evidence in both steps: the referee would have stopped it otherwise. Identical successors are merged and their weights added. Since our own pieces and what we see are the same in every surviving particle, our legal moves are the same in every particle too, which the search relies on.

### 3.2 Thinning

When an observation leaves more distinct positions than the budget (`belief_particles=40000`, lowered when the clock is short, section 10), the set is thinned by priority sampling (`particles.hpp`): weighted sampling without replacement in which a survivor lighter than the cut-off is raised to it, so the expected weight of every subset is unchanged. The belief stays an unbiased estimate of the same distribution; only its variance grows.

FogNet's guess at the hidden squares steers who survives (`square_prior.hpp`). A particle's score is the sum, over its hidden enemy pieces, of the log-ratio between the network's probability of that piece on that square and of an empty square. Particles compete by `weight * (0.8 * importance / mean importance + 0.2)` with `importance = exp(0.3 * score)`, and a survivor's weight is divided by its survival probability. The network therefore decides which positions are kept, never what the set as a whole says. The 0.2 share that ignores the network (`thin_defensive`) keeps the positions it dislikes represented by a plain sample rather than by rare survivors with huge weights.

### 3.3 Recovery

The particle set is never left empty. If an observation kills every particle (the true position was thinned away earlier), the belief climbs a ladder (`Belief::recover`, `recover.hpp`):

1. Replay the recent plies from a saved checkpoint (one is kept every 4 observations, the last 4 are held) with fresh randomness and a budget of up to 40,000 particles, inside a wall-clock allowance of 2% of the clock (0.05 to 1 s).
2. If no replay ends in a consistent set, rebuild up to 400 positions from the current observation alone: everything visible is copied; hidden enemy pieces are placed on fogged squares, starting from where an earlier particle had them where possible; a candidate is accepted only if it shows exactly the observation and the referee would not have ended the game there. The belief is then marked degraded in the log.

### 3.4 The opponent model

The weight of an opponent move is the single most important number in the filter, because most opponent moves are never seen. It comes from a learned model, `opp.bin` (`sprint/search/oppnet.hpp`, fitted by `sprint/train/train_opp.py` on rows written by `sprint/data/build_oppdata.py` from archived ladder games):

- **Input:** one token per piece, seen from the mover's side: square, piece type, owner, and whether the side that does not own it currently sees it; four more tokens for the castling rights. The mover in a particle is the opponent, and what it can and cannot see is part of the input.
- **Network:** sum of token embeddings (512) -> ReLU -> dense (512) -> ReLU -> one score for each of the 4,096 from-to pairs. It is small enough to run once per particle, in plain C++ (there is an AVX2 build of the library for this).
- **Use (`NetPrior`):** a move's weight is `exp(score)`, promotions share their pair's score (under-promotions count 0.03 of it), and after normalising, 5% of a uniform distribution is mixed in (`prior_floor=0.05`) so that the model can never rule a move out.

The same C++ code turns a position into tokens when the fitting data is written and when the belief asks, so training and play cannot drift apart. For a large belief the model's calls are shared between up to four threads (`prior_threads=4`); the result does not depend on the number.

Two hand-written models remain in the code (`prior.hpp`). `TacticalPrior` (captures, checks and castling weighted against quiet moves) is what the search uses for an opponent that does not know it is in check (section 4.3); `prior_check_weight=0.4` sets its check factor. `EvalPrior` (moves weighted by the tuned evaluation, `prior_eval_strength=0.75`) is the belief's model only if `opp.bin` cannot be loaded; with the file in place that option has no effect.

### 3.5 What the network corrects at decision time

Two more adjustments are made on a copy of the particles handed to the search; the stored belief is not changed (`search_particles` in `capi.cpp`):

- **Check calibration.** When the belief holds both kinds of particle, those in which our king is attacked right now are rescaled as one group so that their mass becomes `0.5 * (mass in the belief) + 0.5 * (FogNet's check probability)`. A belief that has lost track of a hidden attacker understates that mass, and the check head, which is trained on exactly this question, pulls it back.
- **Square-prior weighting** of particles at decision time exists as well, but v16 runs with `--guide weight_strength=0.0`: the square prior steers thinning only.

## 4. The search

### 4.1 What is searched

The search (`sprint/search/search.hpp`, `search.cpp`) is a determinised one: it does not search the game of hidden information. For every pair (particle, our move) it runs a perfect-information alpha-beta inside that particle, and a move's value is an aggregate over particles. Each (particle, move) pair is searched with a full window of its own, so every move gets a value in every particle rather than a bound.

The set that is searched is the belief thinned to at most 2,000 particles (`max_search_particles`, by the same priority sampling) and sorted heaviest first. Two workers (`--threads`, default 2) each take every second particle at every depth, so a worker's transposition table still holds what it learned about its particles one depth earlier.

Values are utilities in [-1, 1]: a centipawn score becomes `0.99 * tanh(score / 600)`, taking the king is +1 and losing it -1, slightly less the longer a forced king capture takes.

### 4.2 Alpha-beta inside a particle

`alphabeta.hpp` / `alphabeta.cpp` search the rules as the referee applies them: the side to move wins if it attacks the enemy king, loses if it has no move, and draws at 100 half-moves; a move that leaves the own king attacked is simply a losing move. Leaves are resolved by a capture search of up to six plies, in which a side whose king is attacked may try every move for two plies instead of standing pat. Moves are ordered by the table's remembered move, captures by most valuable victim, two killer moves and a history table.

v16 turns on the two prunings and the table:

- `null_reduction=2`: from depth 3, where the side to move stands at or above beta, has a piece besides pawns and king, and its king is not attacked, the opponent gets two moves in a row at reduced depth; if the value still holds, the node is cut. A win found by passing is not counted as a win.
- `late_reduction=1`: every move after the first is searched with a null window first; from depth 3, quiet moves late in the ordering are also searched a ply short (two when depth and ordering are both far along). A move that beats alpha that way is searched again in full.
- `tt_megabytes=64`: a transposition table per worker (`tt.hpp`), kept between game moves. A stored value is trusted only at exactly the depth it was computed for; the stored move orders the search at any depth.

Without the two prunings the value returned is the exact minimax value of the depth-limited tree; with them the search trades that exactness for depth.

### 4.3 Two corrections for what the opponent cannot see

Inside a particle the opponent sees everything, which a real one does not. Two root-level corrections put some of the fog back (`value_of` in `search.cpp`):

- **Hidden check (`trust`, default 0.3).** When our move attacks their king and none of the attackers stands on a square they see, the move's value in that particle is `0.7 * minimax + 0.3 * expectation`, the expectation taken over an opponent that picks its reply by the simple move model without knowing of the attack; every reply that leaves the king attacked is a win for us.
- **Unnoticed move (`unaware=0.3`).** From depth 2 on, for each particle the search works out the opponent's best move had we passed, and what the opponent would see then. If one of our moves leaves the opponent exactly that view, it has no way of noticing the move, and the value moves 30% of the way towards the value after that "as if nothing happened" reply, whenever that is better for us than the best reply.

### 4.4 Depth and the anytime rule

Depth grows by one ply at a time over the whole search set while time lasts; depth counts our move. The time of the next depth is predicted from the last one (a growth factor kept between 4 and 12) and a depth that would not fit is not started, with two exceptions that matter when the fog is thick and 2,000 particles are slow:

- `partial_second=1`: if depth 2 is cut short but finished at least a twentieth of the set, its values on those particles (the heaviest) are used instead of depth 1 on all of them. A move judged without the reply to it is hardly judged.
- `deepen_fraction=0.15`: depths up to 3 are started even when they are not expected to fit, and count if they finish at least 15% of the set (and at least 32 particles).

Otherwise the values used are those of the last depth that scored every move on the same particles. With few particles left the search reaches considerably more plies than with a full set.

### 4.5 From particle values to one move

For each of our moves the search also scans the particles for the probability that the reply can take our king at once (`p_immediate_loss`); it uses the whole belief, not just the search set, when that fits into the first quarter of the budget. The final choice (`aggregate`, `pick`, `score_of`) is then:

1. **Risk-averse mean (`aversion=3.0`).** A move's value is `-log(mean(exp(-3 * value))) / 3` over the particles, by weight. This equals the mean when the particles agree and moves towards the worst of them when they do not. The reason is a selection effect: the move that looks best is disproportionately one whose danger the belief understates, and opponents aim their hidden pieces at ours.
2. **Loss rule (`loss_tolerance=0`).** Only the moves whose `p_immediate_loss` is the smallest of any move are allowed.
3. **Score.** Among the allowed moves, the one with the highest

   `value + 0.15 * prior - 0.03 * repeats - max(0, risk - p_immediate_loss)`

   is chosen. `prior` is FogNet's probability of the move (`prior_bonus=0.15`); the prior also orders the root moves. `repeats` counts earlier occurrences of the placement of our own pieces after the move (at most 3), which keeps the bot from shuffling into a threefold repetition that the in-particle search does not know about. `risk` is FogNet's estimate that the move leaves our king capturable; with `risk_rule=2`, `risk_strength=1` only the part of it that the particles did not see is taken off the score, and the loss rule is left to the particles.

Options of the launch line and the defaults they rely on:

| Option | Value | Effect |
| --- | --- | --- |
| `belief_particles` | 40000 | most particles the belief keeps |
| `prior_floor` | 0.05 | uniform share mixed into the opponent model |
| `prior_threads` | 4 | threads for the opponent model on a large belief |
| `max_search_particles` | 2000 (default) | size of the search set |
| `aversion` | 3.0 | risk-averse aggregation over particles |
| `trust` | 0.3 (default) | weight of the unaware opponent after a hidden check |
| `unaware` | 0.3 | weight of the "as if nothing happened" reply to a move the opponent cannot notice |
| `loss_tolerance` | 0 | choose only among the moves least likely to lose the king at once |
| `risk_rule`, `risk_strength` | 2, 1 | the network's king-loss risk beyond the particles' lowers the score |
| `prior_bonus` | 0.15 | bonus per unit of the network's move probability |
| `repetition_penalty` | 0.03 (default) | per earlier occurrence of our own placement |
| `tt_megabytes`, `null_reduction`, `late_reduction` | 64, 2, 1 | table and prunings of the in-particle search |
| `partial_second`, `deepen_fraction` | 1, 0.15 | use a depth that was cut short (section 4.4) |

All numeric options are listed under `OPTIONS` in `sprint/search/capi.cpp`; the `time_*` and `engine_*` names are read by the Python player instead (sections 7 and 10).

## 5. The tuned evaluation

Leaves are scored by a linear evaluation whose weights were fitted rather than written (`sprint/search/eval.hpp`, `features.hpp`; fitting in `sprint/train/tune_eval.py` on rows from `sprint/data/build_positions.py`). A position's score is

`piece-square terms + weights * (features of the side to move) + weights * (features of the other side) + tempo`,

computed once with the weights for a full board and once with those for an empty one, the two mixed by the game phase (24 = all pieces on: 4 per queen, 2 per rook, 1 per minor piece).

The features are counts chosen for this game rather than for chess. Besides the usual ones (mobility by piece, pawn shelter, attackers of the king's zone, hanging pieces, pieces attacked by something cheaper, passed pawns by rank, doubled and isolated pawns, bishop pair, rooks on open files, castling rights), they split the open lines out of a king into squares its side sees and squares it does not, count unseen squares from which a knight would attack the king, count the squares a side sees and the enemy pieces it sees, and tell an attack on the king by a visible piece from one by an invisible piece. A king here is lost to the attack its owner did not see, and what a side sees is an asset in itself.

The fit is a logistic regression on how archived arena games ended: the score is read as the log-odds of the mover winning (300 centipawns per unit of log-odds, so the search's `tanh(score / 600)` is the expected result), and rows are weighted by the rating of the weaker team in the game. The same C++ extractor produces the fitting data and the scores in play.

`eval.json` holds integers in units of 1/16 centipawn and the evaluation runs in integer arithmetic, so every build of the library gives the same score. The shipped file was fitted with the first 49 features of `features.hpp`; the library computes further fog-specific counts (checks available from unseen squares, pieces attacked only by unseen pieces, loose pieces), which weigh nothing in v16. Without a usable `eval.json` the search falls back to a hand-written evaluation (material, piece-square tables, king exposure).

## 6. FogNet

FogNet (`sprint/train/model.py`) is the only part that reasons from the observation history rather than from particles. It is trained by supervised learning on archived ladder games (`sprint/data/build_dataset.py`, `sprint/train/train.py`), where the true board is known after the fact.

**Inputs.** `sprint/data/memory.py` (`PlayerMemory`) is the single implementation behind both the training data and the live bot (`sprint/bot/encoder.py`), and it consumes only what the player was shown. Everything is in canonical orientation: the player to move at the bottom. The 146 input planes are:

- the last 8 observations, one-hot per square (unknown, empty, own piece by type, enemy piece by type, or "before the game");
- for each square, the type of the enemy piece last seen there, if any (6 planes);
- how long ago that was, how long ago the square was last visible, and whether a piece of ours has just disappeared from it (3 planes);
- the from and to squares of our last four moves (8 planes);
- scalars broadcast over the board: our two castling rights, how many enemy pieces of each type we have captured, the ply and the clock.

**Trunk.** A 3x3 convolutional stem and 10 residual blocks of 128 channels with batch normalisation, about 3.4 million parameters. One forward pass per turn on one CPU thread.

**Heads and their use in v16.**

| Head | Output | Trained on | Used for |
| --- | --- | --- | --- |
| `policy`, `promo` | a logit per from-to pair (from two 64-dimensional maps), and a promotion piece per target square | the move played, weighted towards stronger teams and eventual winners; moves that lost at once are not imitated | prior over our moves: root ordering and `prior_bonus`; the move itself if the search library fails |
| `belief` | for each square: no enemy piece, or enemy pawn to king | the true board, on the squares the player did not see | the square prior that steers thinning (section 3.2) |
| `check` | probability that our king is attacked now | the true board | check calibration (section 3.5) |
| `risk` | for each move, probability that it leaves our king capturable | the true board | the risk term of the score (section 4.5) |
| `value`, `danger` | win/draw/loss; per square, attacked by the enemy | game result; true board | training signals only, not read by the bot |

The network runs when the clock prompt arrives, before the turn's pending observations are handed to the belief (`SearchPlayer.prepare`), so the thinning of those very updates already uses its square prior.

## 7. The engine adviser

The search's evaluation is linear and its depth is small. A conventional engine is far stronger on any single known position, so once the search has chosen a move, Stockfish 16 is asked for a second opinion on the positions the belief finds most likely (`sprint/bot/engine_adviser.py`, `SearchPlayer._advise`):

1. **Candidates.** The search's own move and up to five more of its best-rated moves, among those still searched at the last depth and no likelier to lose the king than the search's move.
2. **Positions.** The 16 heaviest particles of the belief, heaviest first, until the adviser's time is used (the first is always taken, and the one in hand is always finished). A particle that Stockfish would not accept as a chess position is skipped.
3. **Rating.** One multi-line call per particle, restricted to the candidates, cut off at `engine_nodes=5000` nodes or the time left. A centipawn score becomes a win probability by a logistic curve. This variant has no check rule, so a candidate may be legal for the referee and no chess move: it is worth 0 if it leaves our king attacked, 1 if it takes the enemy king, and otherwise as little as the worst move the engine did rate there.
4. **Aggregation.** A move's value is the average over the particles by weight, risk-averse as the search's own (`engine_aversion=3.0`, on the utility `2 * probability - 1`).
5. **Overrule (`overrule`).** The engine's best candidate replaces the search's move only if it stands at least `engine_veto=0.03` in win probability above it; a tie or anything less keeps the search's move.

The adviser takes `engine_share=0.15` of the move's search time and the search gets the rest. The search stays in charge of everything the engine cannot know: which moves are candidates at all, the loss rule, and the fog-specific corrections. When the set-up or the variety rule has replaced the search's move, the adviser is not asked.

Stockfish is not shipped as a binary. Its sources and network file travel in the package and `build.sh` compiles them on the arena host (section 10). It runs as a child process with one thread and a 32 MB hash table. A missing, dead or hung engine means no advice and nothing else: the search's move is played.

## 8. Opening behaviour

Four rules act on the first moves, all in `sprint/bot/search_bot.py`. The three that pick a move (variety, set-up, knight before pawn) work from the search's table of rated moves and can only pick one that the search has rated to the last depth and finds no likelier to lose the king than its own choice.

- **Variety (`--variety 6`).** In each of our first six moves, when no set-up move applies, the move is drawn at random (by the game's seed) among the moves within 0.02 of the best score. Two games then differ, which makes the bot harder to prepare against.
- **Set-up "triangle" (`--repertoire triangle`, Black only).** Until it is built or eight moves have passed, Black plays the next of c6, d5, e6, Nd7, Nf6 whose piece still stands at home, and before that any of the pawn captures cxd5, exd5, dxe4 that is available. A set-up move is skipped when the search rates it more than 0.25 below its own choice, or when it would put a piece where a visible enemy pawn takes it. The margin is wide on purpose: the set-up exists to overrule the search where it is systematically wrong in the opening, for instance about taking back on d5 with the queen. Every piece of this set-up lands on a square that something of ours covers. As White there is no set-up.
- **Queen guard.** During the first eight moves the adviser is not asked about a queen move onto a square that the opponent attacks in 15% or more of the belief's weight (counted on the 1,000 heaviest particles; `queen_walk_ins`). The adviser's win probability is nearly flat once a side is far behind, so it rates a lost queen little below a lost pawn, and the belief gives a natural developing move it never saw only a modest weight.
- **Knight before pawn.** During the first eight moves, outside the set-up: if the move to be played is a pawn step onto an empty square that, after the step, only our queen covers (the king does not count), and a knight still at home could cover that square first, the knight move is played instead, provided the search rates it within 0.15 of its own choice and it does not land where a visible enemy pawn takes it (`knights_first`, `_knight_first`). A pawn exchanged on such a square would leave the queen to take back into pieces we have not seen.

## 9. The prepared table

Some opponents are deterministic enough to repeat a game. The prepared table (`sprint/bot/prepared.json` in the package, `models/v16/prepared.json` in this tree; `trail_start`, `trail_at`, `trail_after`, `SearchPlayer._prepared`) stores what to do in such games without ever identifying the opponent.

**The key.** The bot keeps a trail: a chained 128-bit BLAKE2b hash that starts from its colour and absorbs, at each of its turns, the observation the move is chosen on and then the move it played:

```
key(turn)   = H(trail | view)        the key of this turn
trail       = H(key(turn) > move)    after the move is sent
```

A key therefore names one exact history from our seat: every view we have chosen a move on and every move we have played, from the first move on. A single different square in any view, or one different move of ours, gives unrelated keys for the rest of the game. That is why only a game that is the stored one, move for move as we see it, reaches an entry, and why the table costs nothing in any other game: a lookup that misses changes nothing.

**An entry** names a move, positions, or both:

- `move`: the move to play at this turn. It overrides the search, the set-up, the variety rule, the adviser and the knight rule, provided it is legal by the bot's own tracker.
- `fens` (with optional `weights`): the true position at this turn in the stored game. The belief is replaced by it before the search runs (`Belief::reset`), so the search and the adviser work on the real board instead of on thousands of candidates, and the filter continues from there.

The shipped table has 196 entries: 152 name only a move, 42 only a position, one both, and one two weighted positions. Among them is the key of White's very first turn, so v16 always opens 1.d4 as White. The table was built offline from archived ladder games.

**An optional time window (in the tree after the tag `ladder-v16`; never played on the ladder).** As Black, the view before the first move is the same whatever White played and whoever White is, so the table alone cannot tell opponents apart at move one. The referee starts White first and the arena freezes a bot while the other side moves, so the time Black sat idle before its first turn is roughly the time White's first move took. The bot measures it (wall time less its own processor time since the end of start-up; logged as `wait` on its first move), and an entry may carry `"wait": [low, high]`: when the measured time lies outside the window the entry is ignored. `models/v17-candidate/prepared.json` uses this for one entry, Black's first move. The arena's own switching overhead inside that time was never measured, which is one reason the candidate did not go live.

The key of each of the first 24 turns is written to the log (its first eight hex digits), so that a ladder game can be checked against the table afterwards.

## 10. Time management and safety nets

**Time plan (`TimePlan`, `move_seconds`).** A whole move, belief update and network included, may cost

`clamp(0.05 * clock + 1.2, 0.05, 12)` seconds,

never more than `clock - 2` (a time-out is a loss, so two seconds are never planned away) and, with only the reserve left, a few tens of milliseconds. The search receives what remains after the belief update, and gives 15% of that to the adviser. With a 2 s increment, a bot that spends every allowance in full settles at a clock of `(2 - 1.2) / 0.05 = 16` seconds; early moves get about 10 s.

**Belief size by clock (`particle_budget`).** Updating a large belief costs time the clock may not have: below 30 s the belief keeps at most 20,000 particles, below 10 s at most 5,000. A recovery (section 3.3) gets 2% of the clock, between 0.05 and 1 s.

**Nothing is compiled on the game clock.** The package carries C++ sources only. Its `build.sh`, run by the arena inside the build limit, compiles the search library (a plain build, and on x86-64 a population-count build and an AVX2 build that compute the same values; `pywrap.py` loads the fastest one the CPU supports), compiles Stockfish, and then runs the bot's self-test: the network, the evaluation, the opponent model and the engine are loaded and the first move of each colour is played. If any part fails, the build fails and the upload is rejected, instead of a weakened bot going live unnoticed. `run.sh` sets `FOW_SEARCH_NO_BUILD=1`, which turns a missing library into an error rather than a compile.

**Fallbacks.** Every stage is wrapped so that its failure costs that stage only:

| What fails | What plays |
| --- | --- |
| a mistyped option, an unreadable weights file | the default for that setting (hand-written evaluation, hand-written opponent model, default time plan) |
| the network | the search alone; the square prior and check probability are cleared |
| the adviser (cannot start, dies repeatedly, or hangs and is killed) | the search's move |
| a set-up or knight step, a prepared-table lookup | the move as it stood before that step |
| the belief (no consistent particle) | checkpoint replay, then a rebuild from the observation (section 3.3) |
| the search library, any other error while choosing, or an illegal move | the network's first choice among the legal moves; without the network, the most valuable capture in sight, else a random legal move |
| the player object itself | the protocol loop (`sprint/bot/protocol.py`) keeps its own observation tracker and answers every clock prompt with a random legal move |

**Problem lines.** Every caught failure writes one line to stderr (`[search_bot] problem: ...`, `[engine_adviser] problem: ...`, `[protocol] ... failed; using fallback`), and every move writes one JSON line with the search statistics, the belief's state, what the adviser said, whether a set-up or prepared entry applied, the count of fallbacks so far and the peak memory. The packaging check (`sprint/box/package_bot.py --check`) unpacks the ZIP into an empty directory, builds it, plays both colours against the starter baseline, and fails if any problem line or fallback appears. stdout carries the protocol and nothing else.

## 11. Code map

| Path | Role |
| --- | --- |
| `sprint/bot/protocol.py` | the stdin/stdout protocol loop; last-resort fallback |
| `sprint/bot/search_bot.py` | `SearchPlayer`: time plan, belief update, order of the decision stages, set-ups, variety, queen guard, knight rule, adviser plan and `overrule`, prepared table |
| `sprint/bot/hybrid_bot.py` | `HybridPlayer`: FogNet outputs handed to the search library; the entry point of the ladder bot; `--self-test` |
| `sprint/bot/engine_adviser.py` | the UCI engine process and its rating of candidates over particles |
| `sprint/bot/encoder.py`, `sprint/bot/model_io.py` | live network inputs; loading a checkpoint and running it |
| `sprint/bot/net_bot.py` | the network playing alone (a measuring stick; also `move_scores`) |
| `sprint/data/memory.py`, `sprint/data/features.py` | what a player has been shown, as network inputs; encoding constants |
| `sprint/data/fetch_replays.py`, `replay_store.py`, `build_dataset.py`, `build_positions.py`, `build_oppdata.py` | replay archive and the three datasets (FogNet, evaluation, opponent model) |
| `sprint/train/model.py`, `train.py`, `data.py` | FogNet: planes, trunk, heads, losses, training |
| `sprint/train/tune_eval.py` | fit of the tuned evaluation |
| `sprint/train/train_opp.py` | fit of the learned opponent model |
| `sprint/engine/fow.hpp`, `fow.cpp` | rules and visibility in C++, written to agree with the course referee; differential tests in `fow_oracle.py`, `fow_cli.cpp` |
| `sprint/search/belief.*`, `particles.*`, `recover.*`, `view.hpp`, `square_prior.hpp` | particle filter, thinning, recovery, observation matching, square prior |
| `sprint/search/prior.hpp`, `oppnet.*` | opponent models: hand-written and learned |
| `sprint/search/features.*`, `eval.*`, `material.*` | evaluation features, evaluations, capture-gain estimate |
| `sprint/search/alphabeta.*`, `tt.hpp`, `attacks.*` | in-particle search, transposition table |
| `sprint/search/search.*`, `search_report.cpp` | move choice over the belief; the per-move statistics |
| `sprint/search/capi.cpp`, `fowsearch.h`, `pywrap.py`, `build.sh` | C interface and option table, ctypes wrapper, build of the library |
| `sprint/box/package_bot.py`, `tools/package_v16.sh` | building and checking the submission ZIP |
| `sprint/arena/` | local paired-colour matches, blunder statistics, ladder game summaries |
| `sprint/opponents/misty_bot.py` | adapter for a third-party sparring bot |
| `tools/fetch_deps.py` | fetches the course starter kit and the Stockfish sources, checked by hash |
| `sprint/tests/` | tests for all of the above |
| `models/v16/` | the four data files of v16 |

## 12. In the tree but off in v16

The following parts are experimental. They are kept because they are tested and documented, but the launch line above does not turn them on, and each is off by default. Their results are in [RESEARCH_LOG.md](RESEARCH_LOG.md).

**Truth head and second opinion.** FogNet has an optional `truth` head that rates every move by the win probability an engine would give it on the true board. With `--truth-checkpoint` and the options `truth_weight` / `truth_thin` it is blended into the adviser's values or decides alone (`_second_opinion`, `blend`). v16 loads no truth network, and the shipped `model.pt` has no such head.

**Hang head and material-risk terms.** A `hang` head (expected material the reply wins) and the search options `hang_strength`, `hang_aversion`, `hang_possible` lower a move's score by material at risk. All are 0 in v16 and the shipped `model.pt` has no hang head. The `risk` head, by contrast, is in use (section 4.5).

**Evaluation net (`--eval-net`).** A small integer network added to the tuned evaluation as a correction (`sprint/search/evalnet.*`, `sprint/train/eval_net.py`), with a second, smaller one for large beliefs (`--eval-net-heavy`). Not loaded in v16: the evaluation is the linear one alone.

**Three-ply hidden-information solve (`solve`).** `sprint/search/solve.*` replays the best few root moves as a small game in which neither side sees everything (our move, their reply, our answer, with information sets for both sides), solved by counterfactual regret minimisation. A move gains the difference between its value in that game and its value in the same game played with open cards. `solve=0` in v16.

**Other root terms.** `caution` (unseen checks against us), `stalk_strength` (their pieces attacked from the fog), `scout` (information a move would reveal), `expect` and `blind` (looks at the likely replies under the learned model), `value_center`, `aversion_slope`, `prior_fade`, `repetition_draw`, `finalists`, `mix_partial_depth` and `search_order` are implemented in `search.cpp` and described in `search.hpp`; all are at their inactive defaults.

**Opponent identification and the larger opponent model.** A team-aware variant of the opponent model (`--opponent-teams`, with the belief accumulating evidence about who the opponent is) and a small transformer for the heaviest particles (`--opponent-former`, `OppFormer`) are supported by the library. v16 loads neither.

**Second policy network (`--policy-checkpoint`) and the RL package.** `sprint/rl/` trains the observation-history policy by search-free self-play, and `--policy-checkpoint` lets such a policy supply the move prior alone. The package is not part of the packaged bot and v16 takes its prior from `model.pt`.

**Other opening tools.** The "slav" set-up (the triangle with the bishop brought out to f5 before ...e6) and `--book` (fixed opening lines for test matches between bots that would otherwise repeat one game) remain selectable and are not used on the ladder.
