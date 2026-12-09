/* C interface to the Fog-of-War belief and search (libfowsearch).
 *
 * One handle plays one side of one game and must be used from one thread at a
 * time.  Sides are 0 = white, 1 = black.  Functions returning int give 0 on
 * success and a negative FOWSEARCH_* code otherwise, unless stated.
 *
 * A game: create; then for every line the referee sends, observe() for an
 * observation and choose() + record_move() for a clock prompt; destroy.
 *
 * With a network on the side, per turn: set_square_prior(), then the turn's
 * observe() calls, then set_check_probability() / set_root_prior() in any
 * order, then choose() and record_move().
 */
#ifndef FOW_SEARCH_FOWSEARCH_H
#define FOW_SEARCH_FOWSEARCH_H

#ifdef __cplusplus
extern "C" {
#endif

#define FOWSEARCH_OK 0
#define FOWSEARCH_BAD_ARGUMENT (-1) /* null pointer, malformed text, unknown option */
#define FOWSEARCH_BAD_STATE (-2)    /* e.g. a move recorded when it is not this side's turn */
#define FOWSEARCH_NO_MOVE (-3)      /* choose() before an observation or without any move */
#define FOWSEARCH_FAILED (-4)       /* an internal error was caught; the handle is still usable */

#define FOWSEARCH_KEY_BYTES 80 /* room for one particle key, NUL included */

typedef struct fowsearch_handle fowsearch_handle;

const char* fowsearch_version(void);

fowsearch_handle* fowsearch_create(int side, unsigned long long seed, int max_particles, int threads);
void fowsearch_destroy(fowsearch_handle* handle);

/* Numeric options; see OPTIONS in capi.cpp for the names (belief and search
 * settings such as "trust", "loss_tolerance", "max_depth", "recovery_seconds"). */
int fowsearch_set_option(fowsearch_handle* handle, const char* name, double value);
int fowsearch_get_option(const fowsearch_handle* handle, const char* name, double* value);

/* The next 64-character observation, in the order received. */
int fowsearch_observe(fowsearch_handle* handle, const char* view);
/* The move this side actually sent, in UCI. */
int fowsearch_record_move(fowsearch_handle* handle, const char* uci);

/* Picks a move within about budget_seconds of wall-clock time.  clock_seconds
 * is the remaining game time (reported back, not otherwise used).  out_uci
 * needs 6 bytes.  stats_json (may be null) receives one JSON object, truncated
 * to nothing if it does not fit. */
int fowsearch_choose(fowsearch_handle* handle, double clock_seconds, double budget_seconds, char* out_uci,
                     char* stats_json, int stats_capacity);

/* The latest choose() again, with every root move ("top" lists them all:
 * m = move, v = value, l = p_immediate_loss, o = outside risk, c = the loss
 * probability the choice used, h = p_hidden_check, p = prior). */
int fowsearch_last_decision(const fowsearch_handle* handle, char* json, int capacity);

/* Optional probabilities for this side's next choice: `ucis` is space
 * separated, `probabilities` has `count` entries.  Cleared by record_move();
 * count = 0 clears it now. */
int fowsearch_set_root_prior(fowsearch_handle* handle, const char* ucis, const double* probabilities, int count);

/* Optional chance, for this side's next choice, that a move leaves its own king
 * capturable (e.g. a network's estimate); same arguments as set_root_prior,
 * every probability in [0, 1].  With the option "risk_strength" = s > 0 the
 * final choice uses, for the moves listed, (1 - s) * p_immediate_loss + s * this
 * value ("risk_rule" 0) or max(p_immediate_loss, s * this value) ("risk_rule" 1),
 * and p_immediate_loss alone for the others.  With "risk_rule" 2 the loss rule
 * keeps using p_immediate_loss and a listed move's score drops by
 * s * max(0, this value - p_immediate_loss).  Cleared by record_move();
 * count = 0 clears it now.  "top" reports it as o (-1: none) and the blend as c. */
int fowsearch_set_root_risk(fowsearch_handle* handle, const char* ucis, const double* probabilities, int count);

/* Optional expected material, for this side's next choice, that the reply to a move
 * wins by captures, as a share in [0, 1] of 1000 centipawns (e.g. a network's
 * estimate); same arguments as set_root_prior.  With the option "hang_strength"
 * = s > 0 a listed move's score drops by s times what this value exceeds the
 * particles' own estimate of the same quantity by, converted to utility; with
 * "hang_rule" = 1 it also rises where this value is the smaller one.  Cleared
 * by record_move(); count = 0 clears it now.  "top" reports it as g (-1: none) and
 * the particles' estimate as gp. */
int fowsearch_set_root_hang(fowsearch_handle* handle, const char* ucis, const double* shares, int count);

/* A guess from outside at the hidden squares, e.g. a network's.  `log_prob` is
 * 64 x 7 row-major [square a1..h8][class]: class 0 = no enemy piece on the
 * square, 1..6 = enemy pawn..king (real board squares).  It stays in force
 * until replaced; a null pointer removes it.  Call it BEFORE the observations
 * it is meant to help with.
 *
 * A particle's score S is the sum, over the squares not visible in the view
 * concerned, of log_prob[square][class the particle has there], every term
 * clamped to at least log(1e-4).
 *   thin_strength    when an observation's successors are thinned to
 *                    max_particles they compete by weight * exp(thin_strength * S)
 *                    and the survivors' weights are corrected, so the belief
 *                    stays an unbiased estimate of the distribution without the
 *                    prior: it decides which particles survive, not what they weigh.
 *   weight_strength  in choose() only, a particle counts with
 *                    weight * exp(weight_strength * S), renormalised (search
 *                    set, root values, p_immediate_loss); the belief keeps its
 *                    own weights.
 * Strengths must be finite and >= 0 and no entry may be NaN; otherwise the call
 * fails and no prior is in force afterwards. */
int fowsearch_set_square_prior(fowsearch_handle* handle, const double* log_prob, double thin_strength,
                               double weight_strength);

/* The network's probability that this side is in check right now, for the next
 * choose() only (record_move() clears it; so does a negative probability).
 * In choose(), let m be the weight of the particles in which this side's king
 * is attacked (after any square-prior weighting).  If strength > 0 and
 * 0 < m < 1, those particles and the others are rescaled as two groups so that
 * the in-check weight becomes (1 - strength) * m + strength * probability;
 * inside a group the proportions stay.  With m = 0 or 1 there is nothing to
 * rescale.  The statistics report "check_mass" (m, always) and "check_target"
 * (when a probability is set).  The belief keeps its own weights.
 * probability must be <= 1 and strength in [0, 1]. */
int fowsearch_set_check_probability(fowsearch_handle* handle, double probability, double strength);

/* ---- inspection, used by the tests ---- */

/* The weight choose() would give each particle now: the belief's, rescaled by
 * the square prior and the check probability when they are set.  Returns how
 * many were written. */
int fowsearch_search_weights(const fowsearch_handle* handle, double* weights, int capacity);

int fowsearch_particle_count(const fowsearch_handle* handle);
/* Copies particles [first, first + count): each key is
 * "<64 squares a1..h8>/<w|b>/<KQkq|->/<ep square|->" in a FOWSEARCH_KEY_BYTES
 * slot (the referee's position_key).  Returns how many were written. */
int fowsearch_particles(const fowsearch_handle* handle, int first, int count, char* keys, double* weights);
/* Weight of the particle equal to the FEN's position, 0 if there is none,
 * negative if the FEN is malformed. */
double fowsearch_weight_of(const fowsearch_handle* handle, const char* fen);
/* Belief counters as one JSON object. */
int fowsearch_belief_stats(const fowsearch_handle* handle, char* json, int capacity);
/* 0 if every particle reproduces the latest observation, the game would have
 * continued in it, and the weights are positive and sum to 1; otherwise 1 and
 * a description in `message`. */
int fowsearch_check(const fowsearch_handle* handle, char* message, int capacity);
/* Replaces the belief by known positions: `fens` are newline separated and
 * must share the side to move; weights may be null (equal). */
int fowsearch_reset(fowsearch_handle* handle, const char* fens, const double* weights, int count);

/* ---- the tuned evaluation (features.hpp, eval.hpp) ---- */

/* Makes this handle's searches score positions with the tuned evaluation: `count`
 * must be its number of weights (see fowsearch_eval_layout) in the flat order of
 * eval.hpp.  count 0 goes back to the hand-written evaluation. */
int fowsearch_set_eval_weights(fowsearch_handle* handle, const int* weights, int count);
/* The names of the features, space separated, in the order the weights use. */
int fowsearch_eval_layout(char* out, int capacity);
/* The score of a FEN's position for its side to move: tuned with `count` weights,
 * hand-written with count 0. */
int fowsearch_evaluate(const char* fen, const int* weights, int count, int* score);
/* Makes this handle's searches add a net (evalnet.hpp) to the tuned evaluation: `bytes` is
 * a net file's content, `count` its length.  It counts only while tuned weights are set.
 * count 0 removes it; a file that is not exactly a net for this library's features is
 * refused and whatever was in force stays. */
int fowsearch_set_eval_net(fowsearch_handle* handle, const unsigned char* bytes, int count);
/* The same for the net of the beliefs larger than the option net_max_particles, which the
 * net above is not used for (without one the tuned evaluation searches those alone). */
int fowsearch_set_eval_net_heavy(fowsearch_handle* handle, const unsigned char* bytes, int count);
/* The score a search with these tuned weights (`count` of them, never 0) and this net file
 * (net_count 0: no net) gives a FEN's position, for its side to move. */
int fowsearch_evaluate_net(const char* fen, const int* weights, int count, const unsigned char* net, int net_count,
                           int* score);
/* The fitting data for one game given as its moves ("e2e4 e7e5 ..."): one row per
 * position before a move.  boards: 64 codes per row from the mover's side (0 empty,
 * 1..6 its pawn..king, 7..12 the other side's); features: 2 * (number of features)
 * per row, the mover's then the other side's; phases: one per row.  Returns the
 * number of rows (at most `capacity`), negative for a move that cannot be played. */
int fowsearch_game_features(const char* ucis, unsigned char* boards, short* features, int* phases, int capacity);

/* ---- material at risk (material.hpp) ---- */

/* The most material, in centipawns (0..1000), the side to move of a FEN's position
 * can win by captures and promotions alone; negative for a malformed FEN. */
int fowsearch_capture_gain(const char* fen);
/* Training labels for one game given as its moves: for every position before a move
 * and every move available in it, what the reply to that move can win (centipawns).
 * All moves are written one after another (from, to, promo as squares 0..63 and
 * piece type 0 or 2..5) and counts[i] is the number belonging to position i.
 * Returns the number of positions; negative for an unplayable move or if
 * `move_capacity` / `capacity` is too small. */
int fowsearch_game_move_losses(const char* ucis, unsigned char* from, unsigned char* to, unsigned char* promo,
                               short* loss, int* counts, int move_capacity, int capacity);

/* Fitting data of the learned opponent model (oppnet.hpp, game_tokens) for a game given as moves from the
 * start position; one row per position before a move.  Per row: 36 tokens (padded with -1), 4 history
 * squares, 128 move classes (from * 64 + to from the mover's side, padded with 0xFFFF) with their flags and,
 * if `weight_count` is not 0, the weight the hand-written opponent model (the tuned evaluation `weights` at
 * `strength`, with the capture, check and castling factors) gives each class; then the number of classes,
 * the index of the move played and whether it left the other side's observation unchanged.
 * `hand` may be null when `weight_count` is 0.  `relations` not 0: the tokens also say whether a piece is
 * attacked and whether it is guarded (opp_tokens).  Returns the number of rows; negative for an unplayable move. */
int fowsearch_game_tokens(const char* ucis, const int* weights, int weight_count, double strength,
                          double capture_weight, double check_weight, double castle_weight, short* tokens,
                          short* history, unsigned short* legal, unsigned char* flags, float* hand, short* counts,
                          short* played, unsigned char* quiet, int capacity, int relations);

/* The same with one more array: per row 16 "memory" tokens (padded with -1), the pieces of the other side the
 * mover remembers from earlier turns — (square from the mover's side) * 6 + piece type - 1 (oppnet.hpp). */
int fowsearch_game_tokens_memory(const char* ucis, const int* weights, int weight_count, double strength,
                                 double capture_weight, double check_weight, double castle_weight, short* tokens,
                                 short* history, unsigned short* legal, unsigned char* flags, float* hand,
                                 short* counts, short* played, unsigned char* quiet, int capacity, int relations,
                                 short* memory);

/* The learned opponent model (oppnet.hpp): `count` floats in OppNet's flat layout for hidden layers of
 * `first` and `second` units.  From then on the belief weights the other side's moves by it (option
 * `prior_net` is its sharpness; 0 switches back to the hand-written model).  count 0 removes it. */
int fowsearch_set_opponent_net(fowsearch_handle* handle, const float* flat, long long count, int first, int second);
/* Who the opponent is, for a network fitted with the teams' names: `n` numbers (the network's first width) added
 * to its first layer.  n 0 removes it; a vector of another length is refused. */
int fowsearch_set_opponent_context(fowsearch_handle* handle, const float* context, int n);
/* The teams a network fitted with their names knows: `rows` vectors of `width` numbers (the network's first
 * width; by convention the last row is "anybody else").  The belief then keeps, for each, how likely it made
 * what was observed (fowsearch_opponent_evidence; option `evidence_parents`).  rows 0 removes them. */
int fowsearch_set_opponent_teams(fowsearch_handle* handle, const float* table, int rows, int width);
/* That evidence: one number per team, sums of log-likelihoods over the opponent's moves so far up to a common
 * term (differences count).  Writes at most `capacity` and returns how many there are (0: none yet). */
int fowsearch_opponent_evidence(fowsearch_handle* handle, double* out, int capacity);
/* The larger opponent model (oppnet.hpp, OppFormer) next to the network above: `count` floats in its flat layout for
 * the given sizes.  The belief then asks it about its heaviest particles (option `prior_close`, how many; 0: none)
 * and the network about the rest.  It needs the network to be set as well.  count 0 removes it. */
int fowsearch_set_opponent_former(fowsearch_handle* handle, const float* flat, long long count, int width, int layers,
                                  int heads, int inner, int key);
/* Its scores for the moves `ucis` (space separated) of a FEN's position (tests). */
int fowsearch_debug_former_scores(const char* fen, const float* flat, long long count, int width, int layers, int heads,
                                  int inner, int key, const char* ucis, float* out, int capacity);
/* The network's scores for `n` move classes (from * 64 + to from the mover's side) of a FEN's position (tests). */
int fowsearch_debug_opp_scores(const char* fen, const float* flat, long long count, int first, int second,
                               const unsigned short* classes, int n, float* out);

/* The alpha-beta by itself (tests and measurements): the hand-written evaluation's score of a
 * FEN's position for its side to move after searching every depth up to `depth` with a full
 * window, and the nodes that took.  tt_megabytes 0: no table; the reductions as the options
 * of the same names (0: the exact search). */
int fowsearch_debug_search(const char* fen, int depth, int tt_megabytes, int null_reduction, int late_reduction,
                           int* score, long long* nodes);
/* The solver of solve.hpp on a matrix of my utilities (rows * columns, row-major), one particle (tests only).
 * kind 0: the rows are root moves of mine that they cannot tell apart, the columns their replies;
 * values and strategy receive one entry per row.  kind 1: one root move, the rows are their replies,
 * which I cannot tell apart, the columns my answers; values and strategy receive one entry.  kind 2: as
 * kind 0, but they see which move I made.
 * model (may be null: even) gives the learned opponent's probability of each reply; bonus (may be null: none)
 * one addition per root move to its value while my strategy is learned; tremble as in solve.hpp.  open (may be
 * null) receives each root move's value with nothing hidden. */
int fowsearch_debug_solve(int kind, int rows, int columns, const double* payoff, const double* model, const double* bonus,
                          int iterations, double model_share, double tremble, double* values, double* strategy, double* open);
/* The quiescence search's move list for a FEN, space separated (tests only). */
int fowsearch_debug_captures(const char* fen, char* out, int capacity);

#ifdef __cplusplus
}
#endif

#endif /* FOW_SEARCH_FOWSEARCH_H */
