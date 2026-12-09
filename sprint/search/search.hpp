// Move choice over a belief, within a wall-clock budget.
//
// My legal moves depend only on what I see, so they are the same in every
// particle.  Each (particle, root move) pair is scored by an alpha-beta search
// with perfect information inside that particle; a root move's value is the
// weighted mean over particles.  Depth increases while time lasts.
//
// Anytime rule: the values used are those of the last depth that scored every
// root move on the same particles.  Particles are processed heaviest first; if
// not even depth 1 covers them all, the particles that were finished (the same
// ones for every move) are used.
//
// Values are utilities in [-1, 1]: a search score in centipawns is squashed by
// tanh(score / value_scale); taking the king is +1, losing it -1.
//
// Hidden check: when my move attacks the enemy king and none of the attacking
// pieces stands on a square the opponent sees, the opponent may not know.  The
// value of that move in that particle blends the minimax value with an
// expectation over an unaware opponent that picks a reply by the move prior,
// every reply leaving its king attacked being a win for me:
//     (1 - trust) * minimax + trust * expectation.
#ifndef FOW_SEARCH_SEARCH_HPP
#define FOW_SEARCH_SEARCH_HPP

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "belief.hpp"
#include "eval.hpp"
#include "solve.hpp"
#include "tt.hpp"

namespace fowsearch {

struct SearchConfig {
  double budget_seconds = 1.0;
  int threads = 1;                  // 1 or 2 workers
  int max_depth = 32;               // plies, my move included
  std::uint64_t max_nodes = 0;      // 0 = no limit; a limit ends the search like the clock does
  int max_search_particles = 2000;  // a larger belief is thinned to this many (0 = use all)
  int tt_megabytes = 0;             // transposition table per thread (0 = none); never changes a value
  // Depth for exactness inside a particle (alphabeta.hpp, Pruning); both 0: the exact search.
  int null_reduction = 0;
  int late_reduction = 0;
  // Weight of the unaware-opponent expectation after a hidden check.  0.3: in
  // arena games a check the opponent cannot see won at once about 29% of the
  // time against top-10 teams (a visible one about 13%).
  double trust = 0.3;
  // The same idea for every move the opponent has no way of noticing (its view after the move is its view had
  // I passed): with this weight it answers with the reply it would have played anyway — its best had I
  // passed — instead of the best reply to a move it cannot see.  0: the opponent always knows.  (Moves that
  // give a hidden check keep the trust model above.)
  double unaware = 0.0;
  // The same for a hidden check that takes something (below 0: as trust).  The opponent sees its
  // piece go: among teams rated 1750+ such a check won the king 12-20% of the time, a quiet one 30-39%.
  double trust_capture = -1.0;
  // And for a quiet hidden check by a piece the opponent was looking at before it moved (below 0: as
  // trust): it sees the piece gone and looks for it.  Among teams rated 1600+ such a check won the king
  // 10% of the time, one by a piece that had been out of their view 33% (6000 archived games).
  double trust_seen = -1.0;
  // The same fog turned against me: after my move, a reply that attacks my king from squares
  // I will not see may go unanswered.  Such a reply is worth (1 - caution) * minimax - caution
  // to me, and a move is worth no more than the worst of them.  0 leaves the search as it was.
  // It applies only while the belief puts less than caution_check_mass on my king being
  // attacked right now: once a check is suspected, getting out of it is all that counts.
  double caution = 0.0;
  double caution_check_mass = 0.05;
  // Final choice.  loss_rule 1: the best value among the moves whose
  // p_immediate_loss is within loss_tolerance of the smallest; 0: best value.
  int loss_rule = 1;
  double loss_tolerance = 0.03;
  // An outside estimate of p_immediate_loss (RootRisk, e.g. a network's) in the final
  // choice; risk_strength 0 ignores it.  risk_rule 0 blends the two estimates,
  // (1 - risk_strength) * particles + risk_strength * outside; risk_rule 1 takes the
  // larger of particles and risk_strength * outside.  Both change which moves the loss
  // rule allows.  risk_rule 2 leaves that to the particles and only lowers a move's
  // score by the loss they did not see: risk_strength * max(0, outside - particles).
  double risk_strength = 0.0;
  int risk_rule = 0;
  // The same for pieces: an outside estimate (RootHang) of what the reply to a move wins by
  // captures, as a share of kMaxCaptureGain (material.hpp).  The difference to the particles'
  // own estimate of that quantity is taken off the move's score, converted to utility, times
  // hang_strength.  hang_rule 0 counts the difference only where the outside estimate is the
  // larger one; hang_rule 1 counts it both ways, i.e. the outside estimate replaces the
  // particles' (rule 0 is biased against the moves whose danger the particles do see).
  double hang_strength = 0.0;
  int hang_rule = 0;
  // The particles' own estimate by itself, on top of what a move's value already holds of it: the score
  // drops by hang_aversion per thousand centipawns the particles expect the reply to win.  The value
  // weighs a piece at risk against small gains as centipawns do; games do not -- whoever is first a
  // piece up wins nine in ten -- and the moves the search picks are the ones whose risk the belief
  // understates.  Replayed in the seat of the ladder's leader (120 games against teams rated 1850+),
  // 0.45 changes 7% of the choices and takes the moves that lose a piece from 22.5 to 12.6 per 1000
  // (the leader's own: 18.8) with the pieces won and the true position's value unchanged.  0: off.
  double hang_aversion = 0.0;
  // What the belief holds possible, whatever it holds likely: the score drops by hang_possible times the
  // share of the search set's particles -- each counting alike -- in which the reply wins a piece's worth
  // (RootMove::p_hang_any).  The weights say how likely a hidden piece is to stand somewhere, and on the
  // moves the search picks they say too little: replayed over our own ladder games with every pick judged
  // on the true board one reply ahead, 0.3 takes the picks that leave a piece from 19.8 to 12.6 per 1000 at
  // level material (the weighted estimate at its best weight: 15.2) for 1.8 fewer that win one.  A move of
  // the queen counts at hang_possible_queen instead (below 0: the same weight): four in five of the picks
  // that lose a queen's worth are queen moves, and 2 on those alone takes them from 4.4 to 1.3 per 1000.
  double hang_possible = 0.0;
  double hang_possible_queen = -1.0;
  // How the particles' values of a move become one.  0: their weighted mean.  Above 0 the
  // particles in which the move does worse count for more: the value is
  // -log(mean(exp(-aversion * value))) / aversion, which is the mean for values that agree
  // and moves towards the worst of them as aversion grows.  The belief understates how often
  // the reply to the move we pick wins material (measured on our own games: where it said
  // 14% it was 23%, where it said 28% it was 48%), because we pick the moves it is wrong
  // about in our favour and because opponents aim their hidden pieces at us.
  double aversion = 0.0;
  // The aversion follows the standing: it is multiplied by 1 + aversion_slope * (the best mean value
  // among the moves, -1..1), kept between a quarter and two and a half times itself.  Whoever is first a
  // piece ahead wins nine games in ten: ahead, safety first; behind, there is less to lose.
  double aversion_slope = 0.0;
  // The fog turned against the opponent's pieces: after my move, a piece of theirs (knight or
  // better) that I attack only from where they do not see, and can take with profit, is still
  // there to be taken after their reply about a third of the time against teams rated 1800+
  // (three times in four below 1600).  The search's opponent sees everything and moves it.
  // A move's score gains stalk_strength times that profit (as utility); 0 leaves it out.
  double stalk_strength = 0.0;
  // What a move would show me.  A search inside the particles cannot want to know anything: in each
  // of them everything is known already.  Yet the same bot with its belief set right before one
  // move in seventeen wins 62% against itself, is first a piece up half again as often and keeps
  // nine won games in ten instead of three in four.  A move's score gains `scout` per nat of the
  // entropy of my own view after it over the search set (RootMove::scout, less the least any move
  // has): how finely what I would see sorts the positions I hold possible.  0: off.
  double scout = 0.0;
  double value_scale = 600.0;       // centipawns per unit of tanh argument
  // Where the squashing is centred.  At 0 a value is tanh(score / value_scale), the chance of winning as
  // the evaluation has it; once a side is a rook ahead that is flat, a piece more or less moves it by a
  // hundredth, and the choice among my moves is made by whatever else is in the score.  On the ladder
  // that is where games go: first a piece up, we won three in four where the teams above us win nine in
  // ten, and two thirds of the pieces we gave back had a safe move in the table at the same value.
  // value_center takes this share of the standing -- the evaluation of the position before I move,
  // averaged over the search set (Decision::standing) -- out of every score before it is squashed:
  // at 1 a move is worth what it changes, a knight the same when I am winning, level or losing.
  // King captures keep their values; a drawn game is tanh(-center / value_scale).
  double value_center = 0.0;
  // The part of the standing the centring leaves alone, in centipawns: within this much of level
  // nothing changes (the settings were tuned there), and beyond it the squashing is centred on
  // what the standing exceeds it by, so that the score I stand on sits on the slope of tanh.
  double value_center_from = 0.0;
  // The standing, in centipawns, from which hang_aversion and hang_possible count (below it they are
  // off for the move): caution costs winning chances at level material and keeps a won game won.
  double hang_from = -1e9;
  // The same by material alone (my men less theirs at kPieceValue, in the heaviest particle), which is
  // what "a piece up" means on the ladder: a good position is not yet a won game.  Both have to hold.
  double hang_from_material = -1e9;
  double exposure_scale = 1.0;      // multiplier on the evaluation's king-exposure term (eval.hpp)
  std::shared_ptr<const EvalWeights> eval_weights;  // the tuned evaluation's weights (null: the hand-written one)
  std::shared_ptr<const EvalNet> eval_net;          // the net added to the tuned evaluation (null: none; evalnet.hpp)
  // Centipawns beyond the search window at which a tuned score is taken without the net
  // (evaluate_within); 0: the net is always asked.
  int net_margin = 0;
  // The largest belief the net is used for; 0: any.  A net more than doubles the cost of a node.  Over a
  // few hundred particles the search is six plies deep and one fewer costs little; over thousands it is
  // three deep, and the ply the net costs is the one that sees the recapture.  Beyond this many
  // particles the tuned evaluation searches alone.
  int net_max_particles = 0;
  // The net for the beliefs beyond that (null: none): a small one costs a fraction of a ply there.
  std::shared_ptr<const EvalNet> eval_net_heavy;
  // Against the opponent as it really plays.  The values come from an opponent that sees everything and
  // answers best; real ones often do not know what they would have to answer.  With a learned model of
  // their moves (reply_model: P(reply | position), fitted to ladder games) the best few root moves are
  // looked at once more on the heaviest particles: each likely reply is searched briefly, and the move
  // gains `expect` times the mean, by the model's probabilities, of what those replies leave me above
  // the best reply.  0 or no model: off.
  double expect = 0.0;
  int expect_moves = 4;        // root moves looked at
  int expect_particles = 128;  // particles, heaviest first
  int expect_replies = 6;      // replies per position, likeliest first
  int expect_depth = 1;        // plies searched after a reply
  double expect_share = 0.15;  // of the budget kept for it
  std::shared_ptr<const MovePrior> reply_model;
  // What I will not see coming.  In the search I answer every reply, but a quiet reply to a square outside my
  // view is one I will not know of: with the same model of their moves, the best few root moves lose `blind`
  // times the mean, by the model's probabilities, of what such replies threaten -- for each one that newly
  // attacks a knight, bishop, rook or queen of mine and leaves my king alone, the value if I answer it less
  // the value if I pass and they move again.  0 or no model: off.
  double blind = 0.0;
  int blind_moves = 4;         // root moves looked at
  int blind_particles = 64;    // particles, heaviest first
  int blind_depth = 1;         // plies searched after the reply, answered or not
  double blind_share = 0.1;    // of the budget kept for it
  // A reply the model all but expects is one my belief will hold too: each threat counts by (1 - q)^blind_surprise,
  // q its share of the probability of all their quiet replies outside my view.  0: every one a full surprise.
  double blind_surprise = 2.0;
  // The best few root moves once more, as a game in which neither side sees everything (solve.hpp): on a
  // sample of the particles, my move, their reply and my answer, where they must answer alike the moves of
  // mine they cannot tell apart and I the replies I cannot.  A move looked at gains `solve` times what the
  // hiding is worth there -- that game's value less the value of the same game played with open cards --
  // and the choice is made among the moves that my strategy in that game plays at least solve_support
  // times as often as its favourite.  0: off.
  double solve = 0.0;
  int solve_moves = 5;           // root moves looked at
  int solve_particles = 64;      // particles in the game
  int solve_depth = 1;           // plies searched after my answer
  int solve_answers = 4;         // answers one of my infosets chooses between
  // Replies a node of theirs keeps of each kind (SolveConfig::replies); 0: every reply.
  int solve_replies = 0;
  int solve_iterations = 300;    // of the regret minimisation
  // Share of the opponent's replies that follow the learned model (reply_model; without one, none); the rest
  // do whatever is worst for me, knowing the position as it stood before my move.
  double solve_model = 0.5;
  // They learn their replies against my strategy in that game plus this much of every move looked at: they
  // do not know my strategy, only that I play something sensible (solve.hpp).
  double solve_tremble = 0.2;
  double solve_support = 0.5;
  double solve_share = 0.4;      // of the budget kept for it
  double solve_aversion = -1.0;  // how its particles' values become one (below 0: as `aversion`)
  double prior_bonus = 0.05;        // added to a move's value per unit of root prior probability
  // The bonus is a constant in utility while a piece is not: at a value of 0.95 tanh has flattened a
  // rook to a few hundredths, less than the bonus for the move the network likes, and the bot gives
  // material back when it is winning and throws more after it when it is losing.  prior_fade 1 scales
  // the bonus by the slope of the squashing at the standing, 1 - best^2 (best: the best value among
  // the moves the choice is made from), so that it is worth the same in centipawns everywhere;
  // 0 leaves it flat, values between blend the two.
  double prior_fade = 0.0;
  // Taken off a move's value for each earlier time (at most kMaxRepeats) my own
  // pieces stood exactly as they would after it.  The search itself knows no
  // repetition rule; this is what keeps it from shuffling into a threefold draw.
  double repetition_penalty = 0.03;
  // The same seen as what it is, a step towards a draw: each earlier occurrence moves this share
  // of the move's value to 0.  The flat penalty does not stop a bot that is winning by a mile
  // from repeating (a prior bonus outweighs it), and it keeps a losing one from a draw it should take.
  double repetition_draw = 0.0;
  // repetition_draw grows from nothing at a value this far from 0 to its full share at +-1: a side clearly
  // ahead stops repeating and one clearly behind takes the draw, while a game that is about level is left
  // alone.  (Against itself the bot lost with the full share everywhere, 45% of 259: leaving a repetition
  // at a small plus is a risk taken for nothing.)  0: the full share at every value, as before.
  double repetition_draw_from = 0.0;
  int mix_partial_depth = 0;        // 1: when depth d >= 2 is cut short, use it for the particles it finished
  // 1: when depth 2 is cut short but got through at least a twentieth of the search set (the
  // heaviest particles come first), its values on those particles are the decision's, instead of
  // depth 1's on all of them: a move judged without the reply to it is hardly judged.
  int partial_second = 0;
  // Above 0: a depth up to deepen_until is started even when it is not expected to fit on the whole search
  // set, and if it is cut short after at least this share of the particles (the heaviest come first), its
  // values on those are the decision's.  Otherwise the time left would go unused: on the arena host depth 3
  // rarely fits on 2000 particles, and depth 2 does not see a threat that takes a move to carry out (it put
  // a queen where a rook took it a move later; depth 3 on the same belief refused).
  double deepen_fraction = 0.0;
  int deepen_until = 3;
  // Going deeper on the moves that matter: once depth 2 or more is complete, the next depth
  // searches only the `finalists` best moves so far (0: every move at every depth), and the
  // choice is made among those.  A sixth of the moves costs a sixth of the time.
  int finalists = 0;
  double start_fraction = 1.0;      // start the next depth only with this share of its predicted time left
  // The order the search set is worked through, which matters whenever a depth is cut short and its values
  // on the particles it finished are the decision's (the first depth, partial_second, deepen_fraction).
  // 0: heaviest first -- what is finished is then the top of the belief by weight, and whatever stands
  // only in its lighter part (the true position, more often than not, when the fog is thick) has no say.
  // 1: sampling order -- by weight over a uniform draw; the particles finished from the front on are then
  // a fair sample of the whole set, the light ones among them counting for those left out.
  int search_order = 0;
  std::uint64_t seed = 1;           // for thinning the belief down to the search set
};

struct RootPrior {  // optional probabilities for my moves, e.g. from a policy network
  std::vector<fow::Move> moves;
  std::vector<double> probabilities;
};

// Optional chance, for some of my moves, that the move leaves my king capturable.
using RootRisk = RootPrior;
// Optional expected material, for some of my moves, that the reply wins (share of kMaxCaptureGain).
using RootHang = RootPrior;

constexpr int kMaxRepeats = 3;

// Transposition tables kept between calls (one per search thread).  Optional:
// without it choose() makes its own for the duration of the call.
struct SearchMemory {
  std::vector<std::unique_ptr<TranspositionTable>> tables;
  const EvalNet* scored_by = nullptr;  // the net of the search that filled the tables (null: none)
};

// Utility in [-1, 1] of a search score in centipawns: tanh(score / scale), a forced king capture nearer +-1
// the sooner it comes.
double squash(int score, double scale, double center = 0.0);

// Identifies the placement of `side`'s own pieces (and nothing else).
std::uint64_t own_placement_key(const fow::Position& p, fow::Color side);

struct RootMove {
  fow::Move move;
  double value = 0.0;             // weighted mean utility, without the prior bonus
  double p_immediate_loss = 0.0;  // weight of the particles in which the reply can take my king
  double outside_risk = -1.0;     // the RootRisk given for this move (-1: none)
  double p_loss = 0.0;            // what the final choice uses: p_immediate_loss blended with outside_risk
  double outside_hang = -1.0;     // the RootHang given for this move (-1: none)
  double p_hang = 0.0;            // the particles' own estimate of the same (0 unless a RootHang is in use)
  double p_hang_flat = 0.0;       // the same with every particle of the search set counting alike
  double p_hang_any = 0.0;        // share of those particles in which the reply wins a piece's worth
  bool moves_queen = false;       // the piece that moves is my queen
  double p_hidden_check = 0.0;    // weight of the particles in which it attacks their king unseen
  double stalk = 0.0;             // mean centipawns to be won from a piece attacked unseen (0 unless stalk_strength)
  double scout = 0.0;             // nats my view after the move tells the particles apart by, over the least of any move
  double score = 0.0;             // what the final choice maximised: value and every root term
  double expect = 0.0;            // mean utility the likely replies leave on the table (0 unless looked at)
  double blind = 0.0;             // mean utility the replies I would not see threaten (0 unless looked at)
  double solved = -9.0;           // its value in the game of SearchConfig::solve (-9: not looked at)
  double solved_open = 0.0;       // and in the same game with nothing hidden
  double solved_share = 0.0;      // how often my strategy in that game plays it
  double prior = 0.0;
  int repeats = 0;                // earlier occurrences of my own placement after the move (capped)
  bool contender = true;          // searched at the last depth behind `value`; the choice is among these
};

struct Decision {
  bool valid = false;            // false only if there was no particle or no move
  int standing = 0;              // the evaluation before my move, averaged over the search set (centipawns)
  int material = 0;              // my men less theirs at kPieceValue, in the heaviest particle (centipawns)
  fow::Move best;
  int depth = 0;                 // depth behind `value` (0: nothing finished, chosen by safety and order)
  int deepest_started = 0;
  int particles_total = 0;       // particles in the belief
  int particles_searched = 0;    // particles in the search set
  int particles_used = 0;        // particles behind the values
  int particles_deeper = 0;      // of which scored one ply deeper (mix_partial_depth)
  int mismatched = 0;            // particles dropped because their move list differed
  double loss_coverage = 0.0;    // share of the belief's weight behind p_immediate_loss
  // Filled in by the caller that reweights particles for the search (capi.cpp):
  double prior_ess = -1.0;       // effective sample size after square-prior weighting (-1: no weighting)
  double check_mass = -1.0;      // weight of the particles in which my king is attacked now (-1: not computed)
  double check_target = -1.0;    // the mass the network's check probability asked for (-1: none set)
  std::uint64_t nodes = 0;
  double seconds = 0.0;
  std::vector<double> depth_seconds;  // time spent in each depth started, the last one possibly cut short
  SolveStats solve;              // of SearchConfig::solve (valid: its values are behind the choice)
  std::vector<RootMove> moves;   // in root order; `best_index` points into it
  int best_index = -1;

  // One JSON object; "top" lists the `top` best moves by value.
  std::string json(double clock_seconds, const BeliefCounters* belief, std::size_t top) const;
};

// `own_history` (optional) holds own_placement_key of my side after each of my
// earlier moves, and of the position the game or the belief started from.
Decision choose(const std::vector<Particle>& particles, fow::Color me, const MovePrior& prior, double prior_floor,
                const SearchConfig& config, const RootPrior* root_prior = nullptr,
                const std::vector<std::uint64_t>* own_history = nullptr, SearchMemory* memory = nullptr,
                const RootRisk* root_risk = nullptr, const RootHang* root_hang = nullptr);

inline Decision choose(const Belief& belief, const SearchConfig& config, const RootPrior* root_prior = nullptr,
                       const std::vector<std::uint64_t>* own_history = nullptr, SearchMemory* memory = nullptr,
                       const RootRisk* root_risk = nullptr, const RootHang* root_hang = nullptr) {
  return choose(belief.particles(), belief.me(), belief.prior(), belief.config().prior_floor, config, root_prior,
                own_history, memory, root_risk, root_hang);
}

}  // namespace fowsearch

#endif  // FOW_SEARCH_SEARCH_HPP
