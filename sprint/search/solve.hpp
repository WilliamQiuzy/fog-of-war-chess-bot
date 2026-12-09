// The best few root moves once more, as a game in which neither side sees everything.
//
// The search proper (search.hpp) values a move inside one particle at a time, and inside a particle
// both sides see the whole board from then on: the opponent answers a move it has no way of noticing,
// and I answer a reply I will never be shown.  Deeper search of that kind only adds to the pretence.
//
// Here the same particles carry a small game tree, three plies deep, that keeps to what each side
// will know:
//
//   chance   one of the particles, by weight
//   me       a root move (one of the few the search liked best), the same in every particle
//   they     a reply; where two of my moves leave them the same view they cannot tell them apart and
//            must answer both alike.  (They are taken to know the position before my move: the tree
//            holds my particles only, not what they believe about me.)
//   me       an answer; where two (particle, reply) pairs leave me the same views -- the one right
//            after my move and the one after the reply -- I must give the same answer to both
//   leaf     the in-particle search from there, as deep as asked
//
// The tree is solved by counterfactual regret minimisation (CFR+).  The opponent is a mixture: with
// probability `model_share` it replies as the learned model of ladder opponents says (prior.hpp), else
// it is the regret minimiser, free to do whatever hurts most given what it sees.  A root move's value
// is what my best answers earn against that mixture.
#ifndef FOW_SEARCH_SOLVE_HPP
#define FOW_SEARCH_SOLVE_HPP

#include <cstdint>
#include <vector>

#include "../engine/fow.hpp"
#include "alphabeta.hpp"
#include "particles.hpp"
#include "prior.hpp"
#include "tt.hpp"

namespace fowsearch {

constexpr int kMaxSolveAnswers = 8;  // answers of mine an infoset may choose between

// The game in the form the solver works on: positions are gone, only who can tell what apart is left.
struct SolveTree {
  struct MoveNode {    // one root move in one particle: they are to move
    int particle = 0;
    int root = 0;
    int infoset = -1;    // theirs: what they see and may reply; -1: the game ended with my move
    double value = 0.0;  // my utility where it ended
    int first = 0;       // its replies in `replies`, one per reply of the infoset, in the same order
    int count = 0;
  };
  struct ReplyNode {   // one reply to it: I am to move
    int infoset = -1;    // mine; -1: the game ended with the reply
    float value = 0.0f;  // my utility where it ended
    float model = 0.0f;  // the learned model's probability of the reply (1 over a move node's replies)
    int answers = 0;     // where in `answers` my utility after each answer of the infoset starts
  };
  int roots = 0;
  std::vector<double> weight;       // of each particle; sums to 1, and every particle has one node per root
  std::vector<MoveNode> moves;
  std::vector<ReplyNode> replies;
  std::vector<float> answers;
  std::vector<int> reply_actions;   // per infoset of theirs: how many replies
  std::vector<int> answer_actions;  // per infoset of mine: how many answers
};

struct Solution {
  std::vector<double> value;     // of each root move: my best answers against their average strategy
  // The same tree with nothing hidden from my move on: they answer the move they see (the free part of
  // them with its best reply, the rest as the model says), I the reply I see.  This is what a search inside
  // each particle makes of these positions; value - open is what the hiding is worth, and being a
  // difference on the same particles and leaves it is far steadier than either number.
  std::vector<double> open;
  // My average strategy at the root.  Where they cannot tell two of my moves apart, the values of the two
  // come out nearly alike however different the moves are -- that is what an equilibrium is -- and it is the
  // strategy that says which of them can be played every time: the one it plays most.
  std::vector<double> strategy;
  int iterations = 0;
};

struct SolveSettings {
  int iterations = 300;
  double model_share = 0.0;  // of their replies, by the learned model (ReplyNode::model); the rest are free
  // How the particles' values of a root move become one, as SearchConfig::aversion.
  double aversion = 0.0;
  // They learn their replies against my strategy plus this much of every root move.  They do not know my
  // strategy, only that I play something sensible; and a move my strategy has dropped altogether would be
  // one they never learn to answer, its value whatever a reply picked at random leaves.  Near 0 the
  // solution is an equilibrium of the tree; large, they answer an even mixture of the root moves they
  // cannot tell apart.
  double tremble = 0.0;
  // Added to a root move's value while my strategy is learned (not to Solution::value): what the caller
  // knows of the move beyond the tree.  Empty: nothing.
  std::vector<double> bonus;
  // The caller's own value of every root move (e.g. from many more particles than the tree holds).  With
  // it my strategy is learned on base + blend * (value - open): the caller's value, corrected by what the
  // hiding is worth.  Empty: on the tree's value alone.
  std::vector<double> base;
  double blend = 1.0;
  double deadline = 0.0;     // steady-clock seconds (0: none); may end the iterations early, at least one is run
};

Solution solve(const SolveTree& tree, const SolveSettings& settings);

struct SolveConfig {
  int particles = 64;         // the tree's share of the search set (a weighted sample of it when it is larger)
  int depth = 1;              // plies the in-particle search adds after my answer
  int answers = 4;            // answers an infoset of mine chooses between: the ones most often best in it
  // Above 0, a node of theirs keeps only so many replies of each kind and the tree is that much smaller:
  // the ones that leave me least at a glance (what they would play with open cards), the ones that bite
  // (a capture, an attack on my king, on a piece worth more than the mover or on one nothing guards) and
  // the model's favourites.  Moves of mine they cannot tell apart share the replies kept for any of them.
  // One of the replies left out stays too and stands for them all with the model's share of them.
  int replies = 0;
  int iterations = 300;
  int threads = 1;
  double model_share = 0.5;
  double model_floor = 0.05;  // uniform share mixed into the model's probabilities
  double aversion = 0.0;
  double tremble = 0.2;
  double value_scale = 600.0;
  Pruning pruning;
  std::uint64_t seed = 1;
};

struct SolveStats {
  bool valid = false;      // the values were worked out (false: not asked for, or out of time)
  int particles = 0;       // in the tree
  int roots = 0;
  int nodes = 0;           // positions after a reply
  int their_infosets = 0;
  int my_infosets = 0;
  int shared = 0;          // of mine, those that had more than one answer to choose between
  int iterations = 0;
  std::uint64_t search_nodes = 0;
  double seconds = 0.0;
};

// The tree above for `roots` (my moves, legal in every particle of `set`, which is heaviest first), built
// and solved before `deadline`.  `model` may be null: the opponent is then all free.  Of `settings` the
// bonus, base and blend are used (SolveSettings); the rest comes from `config`.  `tables` (may be empty,
// entries may be null) lends one transposition table per worker.  False, with `solution` untouched, if too
// little of the tree was ready in time.
bool solve_roots(const std::vector<Particle>& set, const std::vector<fow::Move>& roots, fow::Color me,
                 const MovePrior* model, const SolveConfig& config, SolveSettings settings, double deadline,
                 const std::vector<TranspositionTable*>& tables, Solution& solution, SolveStats& stats);

}  // namespace fowsearch

#endif  // FOW_SEARCH_SOLVE_HPP
