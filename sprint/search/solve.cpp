#include "solve.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>

#include "eval.hpp"
#include "rng.hpp"
#include "search.hpp"

namespace fowsearch {
namespace {

using fow::Move;
using fow::Position;

constexpr int kMaxThreads = 4;
constexpr double kDraftShare = 0.55;       // of the building time, for every node's own best answer
constexpr double kIterationShare = 0.12;   // of all the time, kept for the iterations
constexpr double kMaxIterationSeconds = 0.15;
constexpr std::size_t kPrefixFloor = 8;    // particles a tree cut short must hold to count
constexpr double kPrefixWeight = 0.3;      // and the share of the sample's weight they must carry
constexpr int kClockIterations = 8;        // iterations between looks at the clock
constexpr double kMaxAversion = 50.0;      // as in search.cpp: beyond it the worst particle decides anyway
constexpr int kAnswerPly = 3;              // plies from the root to the position after my answer
constexpr double kMinTremble = 1e-3;       // see solve(): a move they never meet is a move they never learn to answer

// Regret matching: in proportion to the positive regrets, evenly where there are none.
void match(const double* regret, int count, double* out) {
  double total = 0.0;
  for (int i = 0; i < count; ++i) total += regret[i] > 0.0 ? regret[i] : 0.0;
  for (int i = 0; i < count; ++i) out[i] = total > 0.0 ? (regret[i] > 0.0 ? regret[i] / total : 0.0) : 1.0 / count;
}

// One row per infoset, laid end to end: the regrets, the strategy they give now, its running sum, and
// the counterfactual values of the iteration.
struct Rows {
  std::vector<int> at, actions;
  std::vector<double> regret, now, sum, cfv;

  explicit Rows(const std::vector<int>& counts) : actions(counts) {
    int total = 0;
    for (const int count : counts) {
      at.push_back(total);
      total += count;
    }
    regret.assign(std::size_t(total), 0.0);
    now = sum = cfv = regret;
  }
  void match_all() {
    for (std::size_t i = 0; i < at.size(); ++i) match(&regret[std::size_t(at[i])], actions[i], &now[std::size_t(at[i])]);
  }
  // CFR+: a regret never falls below nothing.
  void learn() {
    for (std::size_t i = 0; i < at.size(); ++i) {
      const std::size_t first = std::size_t(at[i]), last = first + std::size_t(actions[i]);
      double expected = 0.0;
      for (std::size_t k = first; k < last; ++k) expected += now[k] * cfv[k];
      for (std::size_t k = first; k < last; ++k) regret[k] = std::max(0.0, regret[k] + cfv[k] - expected);
    }
  }
  void clear_values() { std::fill(cfv.begin(), cfv.end(), 0.0); }
};

}  // namespace

Solution solve(const SolveTree& tree, const SolveSettings& settings) {
  const double model_share = settings.model_share, tremble = settings.tremble, deadline = settings.deadline;
  Solution solution;
  const std::size_t roots = std::size_t(std::max(tree.roots, 0));
  solution.value.assign(roots, 0.0);
  solution.strategy.assign(roots, roots > 0 ? 1.0 / double(roots) : 0.0);
  if (roots == 0 || tree.moves.empty()) return solution;
  const double model = model_share > 0.0 ? std::min(model_share, 1.0) : 0.0;  // also maps NaN to 0
  const double free_share = 1.0 - model;
  const double doubt = tremble > kMinTremble ? tremble : kMinTremble;  // also maps NaN to the least
  Rows theirs(tree.reply_actions), mine(tree.answer_actions);
  std::vector<double> root_regret(roots, 0.0), root_now(roots, 0.0), root_sum(roots, 0.0), root_cfv(roots, 0.0);

  // How likely reply `r` is at a move node: the free opponent's strategy mixed with the model.
  const auto reply_share = [&](const SolveTree::MoveNode& x, int r) {
    return free_share * theirs.now[std::size_t(theirs.at[std::size_t(x.infoset)] + r)] +
           model * double(tree.replies[std::size_t(x.first + r)].model);
  };
  // What a reply leaves me under the strategy `mine.now` holds.
  const auto reply_value = [&](const SolveTree::ReplyNode& n) {
    if (n.infoset < 0) return double(n.value);
    const std::size_t at = std::size_t(mine.at[std::size_t(n.infoset)]);
    double value = 0.0;
    for (int c = 0; c < mine.actions[std::size_t(n.infoset)]; ++c)
      value += mine.now[at + std::size_t(c)] * double(tree.answers[std::size_t(n.answers + c)]);
    return value;
  };
  const double bend = settings.aversion > 0.0 ? std::min(settings.aversion, kMaxAversion) : 0.0;  // also maps NaN to 0
  // The particles' values of every root move as one (SolveSettings::aversion), under the strategies held now.
  std::vector<double> total(roots, 0.0), mass(roots, 0.0);
  const auto move_value = [&](const SolveTree::MoveNode& x) {
    if (x.infoset < 0) return x.value;
    double value = 0.0;
    for (int r = 0; r < x.count; ++r) value += reply_share(x, r) * reply_value(tree.replies[std::size_t(x.first + r)]);
    return value;
  };
  // Every answer's worth in every infoset of mine, by how the others (chance and they) reach its nodes.
  const auto answer_values = [&] {
    mine.clear_values();
    for (const SolveTree::MoveNode& x : tree.moves) {
      if (x.infoset < 0) continue;
      const double weight = tree.weight[std::size_t(x.particle)];
      for (int r = 0; r < x.count; ++r) {
        const SolveTree::ReplyNode& n = tree.replies[std::size_t(x.first + r)];
        if (n.infoset < 0) continue;
        const double reach = weight * reply_share(x, r);
        if (!(reach > 0.0)) continue;
        double* row = &mine.cfv[std::size_t(mine.at[std::size_t(n.infoset)])];
        const float* utility = &tree.answers[std::size_t(n.answers)];
        for (int c = 0; c < mine.actions[std::size_t(n.infoset)]; ++c) row[c] += reach * double(utility[c]);
      }
    }
  };

  const auto root_values = [&](std::vector<double>& out) {
    std::fill(total.begin(), total.end(), 0.0);
    std::fill(mass.begin(), mass.end(), 0.0);
    for (const SolveTree::MoveNode& x : tree.moves) {
      const double weight = tree.weight[std::size_t(x.particle)], value = move_value(x);
      total[std::size_t(x.root)] += weight * (bend > 0.0 ? std::exp(-bend * value) : value);
      mass[std::size_t(x.root)] += weight;
    }
    for (std::size_t a = 0; a < roots; ++a) {
      out[a] = 0.0;
      if (mass[a] > 0.0) out[a] = bend > 0.0 ? -std::log(total[a] / mass[a]) / bend : total[a] / mass[a];
    }
  };

  // With nothing hidden: each reply met by the best of the answers its infoset chooses between, each move
  // by the reply that is worst for me (their free part) or the model's.
  solution.open.assign(roots, 0.0);
  {
    std::fill(total.begin(), total.end(), 0.0);
    std::fill(mass.begin(), mass.end(), 0.0);
    for (const SolveTree::MoveNode& x : tree.moves) {
      double value = x.value;
      if (x.infoset >= 0) {
        double worst = 1e9, expected = 0.0;
        for (int r = 0; r < x.count; ++r) {
          const SolveTree::ReplyNode& n = tree.replies[std::size_t(x.first + r)];
          double seen = double(n.value);
          if (n.infoset >= 0) {
            const float* utility = &tree.answers[std::size_t(n.answers)];
            seen = double(*std::max_element(utility, utility + mine.actions[std::size_t(n.infoset)]));
          }
          worst = std::min(worst, seen);
          expected += double(n.model) * seen;
        }
        value = free_share * worst + model * expected;
      }
      const double weight = tree.weight[std::size_t(x.particle)];
      total[std::size_t(x.root)] += weight * (bend > 0.0 ? std::exp(-bend * value) : value);
      mass[std::size_t(x.root)] += weight;
    }
    for (std::size_t a = 0; a < roots; ++a)
      if (mass[a] > 0.0) solution.open[a] = bend > 0.0 ? -std::log(total[a] / mass[a]) / bend : total[a] / mass[a];
  }
  const bool based = settings.base.size() == roots;

  for (int t = 1; t <= std::max(settings.iterations, 1); ++t) {
    if (t > 1 && deadline > 0.0 && t % kClockIterations == 0 && steady_seconds() >= deadline) break;
    theirs.match_all();
    mine.match_all();
    match(root_regret.data(), int(roots), root_now.data());
    // Later iterations count for more (linear averaging).
    for (std::size_t a = 0; a < roots; ++a) root_sum[a] += t * root_now[a];
    for (std::size_t k = 0; k < theirs.now.size(); ++k) theirs.sum[k] += t * theirs.now[k];

    // I learn first, answers before the root; they then learn against what I have become.
    answer_values();
    mine.learn();
    mine.match_all();
    root_values(root_cfv);
    if (based)
      for (std::size_t a = 0; a < roots; ++a) root_cfv[a] = settings.base[a] + settings.blend * (root_cfv[a] - solution.open[a]);
    if (settings.bonus.size() == roots)
      for (std::size_t a = 0; a < roots; ++a) root_cfv[a] += settings.bonus[a];
    double expected = 0.0;
    for (std::size_t a = 0; a < roots; ++a) expected += root_now[a] * root_cfv[a];
    for (std::size_t a = 0; a < roots; ++a) root_regret[a] = std::max(0.0, root_regret[a] + root_cfv[a] - expected);
    match(root_regret.data(), int(roots), root_now.data());

    theirs.clear_values();
    for (const SolveTree::MoveNode& x : tree.moves) {
      if (x.infoset < 0) continue;
      const double reach = tree.weight[std::size_t(x.particle)] * (root_now[std::size_t(x.root)] + doubt);
      double* row = &theirs.cfv[std::size_t(theirs.at[std::size_t(x.infoset)])];
      for (int r = 0; r < x.count; ++r) row[r] -= reach * reply_value(tree.replies[std::size_t(x.first + r)]);
    }
    theirs.learn();
    solution.iterations = t;
  }

  double root_total = 0.0;
  for (const double share : root_sum) root_total += share;
  if (root_total > 0.0)
    for (std::size_t a = 0; a < roots; ++a) solution.strategy[a] = root_sum[a] / root_total;
  // Their average strategy, and my best answer to it in every infoset of mine.
  for (std::size_t i = 0; i < theirs.at.size(); ++i) match(&theirs.sum[std::size_t(theirs.at[i])], theirs.actions[i], &theirs.now[std::size_t(theirs.at[i])]);
  answer_values();
  for (std::size_t i = 0; i < mine.at.size(); ++i) {
    const std::size_t first = std::size_t(mine.at[i]), last = first + std::size_t(mine.actions[i]);
    const std::size_t best = std::size_t(std::max_element(mine.cfv.begin() + std::ptrdiff_t(first), mine.cfv.begin() + std::ptrdiff_t(last)) - mine.cfv.begin());
    for (std::size_t k = first; k < last; ++k) mine.now[k] = k == best ? 1.0 : 0.0;
  }
  root_values(solution.value);
  return solution;
}

namespace {

struct ReplyDraft {
  int move = 0;        // which of the position's replies it is
  std::string key;     // of my infoset; empty: the game ended with the reply
  int infoset = -1;
  int best = -1;       // my best answer there, as an index into the position's moves
  float value = 0.0f;  // where the game ended, or what the best answer leaves
  float model = 0.0f;
  float answers[kMaxSolveAnswers] = {};  // what each answer the infoset chooses between leaves
};

struct MoveDraft {
  std::string key;     // of their infoset; empty: the game ended with my move
  int infoset = -1;
  double value = 0.0;
  std::vector<ReplyDraft> replies;
};

using ParticleDraft = std::vector<MoveDraft>;  // one per root move

// What the first look at a root move in a particle keeps: the position after it and their replies.
struct Opening {
  Position after;
  int count = 0;                       // replies; 0: the game ended with my move
  Move replies[fow::MAX_MOVES];
  double probability[fow::MAX_MOVES];  // the model's (even without one)
  int glance[fow::MAX_MOVES];          // what the reply leaves me by captures alone, in centipawns
  bool bites[fow::MAX_MOVES];
  bool kept[fow::MAX_MOVES];
  int stand_in = -1;                   // the reply that stands for the ones left out (-1: none are)
};

// Whether the man that has just come to `to` hits something of `me`: the king, a piece worth more than it
// is, or one that nothing guards.
bool hits(const Position& p, fow::Color me, int to) {
  const fow::PieceType mover = fow::piece_type(p.board[to]);
  const fow::Bitboard occupied = p.occupied();
  fow::Bitboard reach = 0;
  switch (mover) {
    case fow::PAWN: reach = fow::pawn_attacks(~me, to); break;
    case fow::KNIGHT: reach = fow::knight_attacks(to); break;
    case fow::BISHOP: reach = fow::bishop_attacks(to, occupied); break;
    case fow::ROOK: reach = fow::rook_attacks(to, occupied); break;
    case fow::QUEEN: reach = fow::bishop_attacks(to, occupied) | fow::rook_attacks(to, occupied); break;
    case fow::KING: reach = fow::king_attacks(to); break;
    default: break;
  }
  const int worth = mover == fow::KING ? kWin : kPieceValue[mover];  // a king that takes a guarded man is lost
  for (fow::Bitboard targets = reach & p.by_color[me]; targets;) {
    const int sq = fow::pop_lsb(targets);
    const fow::PieceType victim = fow::piece_type(p.board[sq]);
    if (victim == fow::KING || kPieceValue[victim] > worth || !p.attacked_by(me, sq)) return true;
  }
  return false;
}

// The answers an infoset of mine chooses between, and how the choice was made.
struct Mine {
  std::vector<std::pair<int, double>> votes;  // (answer, weight of the nodes where it is the best)
  std::vector<int> candidates;
};

// What tells two nodes apart for the side to move: a tag (the particle for them, who know their own
// pieces; my root move for me), what it has been shown, and the moves it may make.
std::string infoset_key(int tag, const char* first_view, const char* second_view, const Move* moves, int count) {
  std::string key(reinterpret_cast<const char*>(&tag), sizeof tag);
  key.append(first_view, 64);
  if (second_view != nullptr) key.append(second_view, 64);
  for (int i = 0; i < count; ++i) {
    key.push_back(char(moves[i].from));
    key.push_back(char(moves[i].to));
    key.push_back(char(moves[i].promo));
  }
  return key;
}

struct Builder {
  const std::vector<Particle>& sample;
  const std::vector<Move>& roots;
  fow::Color me;
  const MovePrior* model;
  const SolveConfig& config;
  std::vector<ParticleDraft> drafts;
  std::vector<int> reply_actions;  // per infoset of theirs
  std::vector<Mine> mine;

  // Which replies the nodes of one particle keep (SolveConfig::replies).  Root moves they cannot tell
  // apart -- the same key -- must end up with the same ones, in the same order.  False once stopped.
  bool choose_replies(std::vector<Opening>& openings, const ParticleDraft& moves, Searcher& searcher) const {
    const int limit = config.replies;
    for (Opening& opening : openings) {
      std::fill(opening.kept, opening.kept + opening.count, true);
      opening.stand_in = -1;
    }
    if (limit <= 0) return true;
    std::vector<char> grouped(openings.size(), 0);
    for (std::size_t first = 0; first < openings.size(); ++first) {
      const int count = openings[first].count;
      if (grouped[first] || count <= limit + 1) continue;
      std::vector<std::size_t> group;
      for (std::size_t f = first; f < openings.size(); ++f)
        if (!grouped[f] && openings[f].count == count && moves[f].key == moves[first].key) group.push_back(f);
      std::vector<char> keep(std::size_t(count), 0);
      std::vector<double> liked(std::size_t(count), 0.0);
      for (const std::size_t f : group) {
        grouped[f] = 1;
        Opening& opening = openings[f];
        const fow::Color them = ~me;
        for (int r = 0; r < count; ++r) {
          Position next = opening.after;
          const bool takes = next.board[opening.replies[r].to] != 0;
          next.make(opening.replies[r]);
          opening.glance[r] = next.king_capturable() ? kWin : searcher.search(next, 0, -kInfinity, kInfinity, kAnswerPly - 1);
          if (searcher.stopped()) return false;
          opening.bites[r] = takes || (next.board[opening.replies[r].to] != 0 && fow::piece_color(next.board[opening.replies[r].to]) == them &&
                                       hits(next, me, opening.replies[r].to));
          liked[std::size_t(r)] += opening.probability[r];
        }
        // of each kind the `limit` that leave me least; of the model's, its favourites
        std::vector<int> order(std::size_t(count), 0);
        for (int r = 0; r < count; ++r) order[std::size_t(r)] = r;
        std::stable_sort(order.begin(), order.end(), [&opening](int a, int b) { return opening.glance[a] < opening.glance[b]; });
        int best = 0, biting = 0;
        for (const int r : order) {
          if (best < limit) keep[std::size_t(r)] = 1, ++best;
          if (opening.bites[r] && biting < limit) keep[std::size_t(r)] = 1, ++biting;
        }
        std::stable_sort(order.begin(), order.end(), [&opening](int a, int b) { return opening.probability[a] > opening.probability[b]; });
        for (int k = 0; k < std::min(limit, count); ++k) keep[std::size_t(order[std::size_t(k)])] = 1;
      }
      int stand_in = -1;
      for (int r = 0; r < count; ++r)
        if (!keep[std::size_t(r)] && (stand_in < 0 || liked[std::size_t(r)] > liked[std::size_t(stand_in)])) stand_in = r;
      for (const std::size_t f : group) {
        Opening& opening = openings[f];
        for (int r = 0; r < count; ++r) opening.kept[r] = keep[std::size_t(r)] != 0 || r == stand_in;
        opening.stand_in = stand_in;
      }
    }
    return true;
  }

  // Everything one particle adds to the tree, each node with its own best answer.  False once stopped.
  bool draft(std::size_t index, Searcher& searcher) {
    ParticleDraft& moves = drafts[index];
    moves.assign(roots.size(), MoveDraft{});
    std::vector<Opening> openings(roots.size());
    for (std::size_t f = 0; f < roots.size(); ++f) {
      MoveDraft& node = moves[f];
      Opening& opening = openings[f];
      opening.after = sample[index].pos;
      opening.after.make(roots[f]);
      const Position& after = opening.after;
      if (after.king_capturable()) {  // the reply takes my king
        node.value = -1.0;
        continue;
      }
      if (after.halfmove >= fow::FIFTY_MOVE_HALFMOVES) continue;
      const int count = after.gen_moves(opening.replies);
      if (count == 0) {
        node.value = 1.0;
        continue;
      }
      opening.count = count;
      char theirs[65];
      after.observation(~me, theirs);
      node.key = infoset_key(int(index), theirs, nullptr, opening.replies, count);
      if (model != nullptr) {
        move_probabilities(*model, config.model_floor, after, opening.replies, count, opening.probability);
      } else {
        std::fill(opening.probability, opening.probability + count, 1.0 / double(count));
      }
    }
    if (!choose_replies(openings, moves, searcher)) return false;
    for (std::size_t f = 0; f < roots.size(); ++f) {
      MoveDraft& node = moves[f];
      const Opening& opening = openings[f];
      if (opening.count == 0) continue;
      const Position& after = opening.after;
      const Move* replies = opening.replies;
      const int count = opening.count;
      char shown[65];
      after.observation(me, shown);
      double left_out = 0.0;
      for (int r = 0; r < count; ++r)
        if (!opening.kept[r]) left_out += opening.probability[r];
      for (int r = 0; r < count; ++r) {
        if (!opening.kept[r]) continue;
        node.replies.emplace_back();
        ReplyDraft& reply = node.replies.back();
        reply.move = r;
        reply.model = float(opening.probability[r] + (r == opening.stand_in ? left_out : 0.0));
        Position next = after;
        next.make(replies[r]);
        if (next.king_capturable()) {  // a reply that leaves the king attacked lets me take it at once
          reply.value = float(squash(kWin - 2, config.value_scale));
          continue;
        }
        if (next.halfmove >= fow::FIFTY_MOVE_HALFMOVES) continue;
        Move answers[fow::MAX_MOVES];
        const int choices = next.gen_moves(answers);
        if (choices == 0) {
          reply.value = float(squash(-(kWin - 2), config.value_scale));
          continue;
        }
        // My best answer in this node: captures first, so that the bound bites early on the rest.
        int best = -kInfinity;
        for (const bool captures : {true, false}) {
          for (int c = 0; c < choices; ++c) {
            const Move m = answers[c];
            if ((next.board[m.to] != 0) != captures || m.promo == fow::ROOK || m.promo == fow::BISHOP) continue;
            Position child = next;
            child.make(m);
            const int score = -searcher.search(child, config.depth, -kInfinity, -best, kAnswerPly);
            if (searcher.stopped()) return false;
            if (score > best) {
              best = score;
              reply.best = c;
            }
          }
        }
        reply.value = float(squash(best, config.value_scale));
        char mine_view[65];
        next.observation(me, mine_view);
        reply.key = infoset_key(int(f), shown, mine_view, answers, choices);
      }
    }
    return true;
  }

  // Numbers the infosets of the first `count` particles and settles what each of mine chooses between:
  // the answers most often best in it, by the weight of the nodes (the model's replies and an even
  // spread of the free opponent's).
  void number(std::size_t count) {
    const double model_share = model != nullptr && config.model_share > 0.0 ? std::min(config.model_share, 1.0) : 0.0;
    std::unordered_map<std::string, int> their_ids, my_ids;
    for (std::size_t i = 0; i < count; ++i) {
      for (MoveDraft& node : drafts[i]) {
        if (node.key.empty()) continue;
        const auto found = their_ids.emplace(node.key, int(reply_actions.size()));
        if (found.second) reply_actions.push_back(int(node.replies.size()));
        node.infoset = found.first->second;
        for (ReplyDraft& reply : node.replies) {
          if (reply.key.empty()) continue;
          const auto slot = my_ids.emplace(reply.key, int(mine.size()));
          if (slot.second) mine.emplace_back();
          reply.infoset = slot.first->second;
          const double weight = sample[i].weight * ((1.0 - model_share) / double(node.replies.size()) + model_share * double(reply.model));
          std::vector<std::pair<int, double>>& votes = mine[std::size_t(reply.infoset)].votes;
          const auto vote = std::find_if(votes.begin(), votes.end(), [&reply](const std::pair<int, double>& v) { return v.first == reply.best; });
          if (vote == votes.end()) {
            votes.emplace_back(reply.best, weight);
          } else {
            vote->second += weight;
          }
        }
      }
    }
    const std::size_t keep = std::size_t(std::clamp(config.answers, 1, kMaxSolveAnswers));
    for (Mine& infoset : mine) {
      std::stable_sort(infoset.votes.begin(), infoset.votes.end(),
                       [](const std::pair<int, double>& a, const std::pair<int, double>& b) { return a.second > b.second; });
      for (std::size_t k = 0; k < std::min(keep, infoset.votes.size()); ++k) infoset.candidates.push_back(infoset.votes[k].first);
    }
  }

  // What every answer its infoset chooses between leaves in each node of one particle.  False once stopped.
  bool answer(std::size_t index, Searcher& searcher) {
    for (std::size_t f = 0; f < roots.size(); ++f) {
      MoveDraft& node = drafts[index][f];
      if (node.infoset < 0) continue;
      Position after = sample[index].pos;
      after.make(roots[f]);
      Move replies[fow::MAX_MOVES];
      after.gen_moves(replies);
      for (std::size_t r = 0; r < node.replies.size(); ++r) {
        ReplyDraft& reply = node.replies[r];
        if (reply.infoset < 0) continue;
        const std::vector<int>& candidates = mine[std::size_t(reply.infoset)].candidates;
        Position next = after;
        next.make(replies[reply.move]);
        Move answers[fow::MAX_MOVES];
        bool generated = false;
        for (std::size_t k = 0; k < candidates.size(); ++k) {
          if (candidates[k] == reply.best) {
            reply.answers[k] = reply.value;
            continue;
          }
          if (!generated) next.gen_moves(answers);
          generated = true;
          Position child = next;
          child.make(answers[candidates[k]]);
          const int score = -searcher.search(child, config.depth, -kInfinity, kInfinity, kAnswerPly);
          if (searcher.stopped()) return false;
          reply.answers[k] = float(squash(score, config.value_scale));
        }
      }
    }
    return true;
  }

  // The tree of the first `count` particles.
  SolveTree tree(std::size_t count) const {
    SolveTree tree;
    tree.roots = int(roots.size());
    double total = 0.0;
    for (std::size_t i = 0; i < count; ++i) total += sample[i].weight;
    for (std::size_t i = 0; i < count; ++i) tree.weight.push_back(total > 0.0 ? sample[i].weight / total : 1.0 / double(count));
    tree.reply_actions = reply_actions;
    for (const Mine& infoset : mine) tree.answer_actions.push_back(int(infoset.candidates.size()));
    for (std::size_t i = 0; i < count; ++i) {
      for (std::size_t f = 0; f < roots.size(); ++f) {
        const MoveDraft& node = drafts[i][f];
        SolveTree::MoveNode x;
        x.particle = int(i);
        x.root = int(f);
        x.infoset = node.infoset;
        x.value = node.value;
        x.first = int(tree.replies.size());
        x.count = node.infoset < 0 ? 0 : int(node.replies.size());
        tree.moves.push_back(x);
        for (int r = 0; r < x.count; ++r) {
          const ReplyDraft& reply = node.replies[std::size_t(r)];
          SolveTree::ReplyNode n;
          n.infoset = reply.infoset;
          n.value = reply.value;
          n.model = reply.model;
          n.answers = int(tree.answers.size());
          if (reply.infoset >= 0)
            tree.answers.insert(tree.answers.end(), reply.answers, reply.answers + tree.answer_actions[std::size_t(reply.infoset)]);
          tree.replies.push_back(n);
        }
      }
    }
    return tree;
  }
};

// One pass over the first `limit` particles by `threads` workers, each with a searcher of its own that
// stops at `deadline`; worker w takes every threads-th particle from w on.  Returns how many particles
// from the front were finished (the heaviest come first) and adds the nodes searched to `nodes`.
template <typename Work>  // bool(std::size_t particle, Searcher&): false once the searcher has stopped
std::size_t in_lanes(std::size_t limit, int threads, double deadline, const std::vector<TranspositionTable*>& tables,
                     Pruning pruning, std::uint64_t& nodes, Work work) {
  std::atomic<bool> stop{false};
  std::vector<std::unique_ptr<Searcher>> searchers;
  for (int t = 0; t < threads; ++t)
    searchers.push_back(std::make_unique<Searcher>(stop, deadline, 0, std::size_t(t) < tables.size() ? tables[std::size_t(t)] : nullptr, pruning));
  std::vector<char> done(limit, 0);
  const auto lane = [&](std::size_t worker) {
    Searcher& searcher = *searchers[worker];
    for (std::size_t i = worker; i < limit; i += searchers.size()) {
      if (steady_seconds() >= deadline) stop.store(true, std::memory_order_relaxed);
      if (searcher.stopped() || !work(i, searcher)) return;
      done[i] = 1;
    }
  };
  std::vector<std::thread> helpers;
  std::size_t started = 1;
  try {
    for (; started < searchers.size(); ++started) helpers.emplace_back(lane, started);
  } catch (const std::system_error&) {
    // No more threads to be had (process limit): this thread does their share.
  }
  lane(0);
  for (std::thread& helper : helpers) helper.join();
  for (std::size_t worker = started; worker < searchers.size(); ++worker) lane(worker);
  for (const auto& searcher : searchers) nodes += searcher->nodes();
  return std::size_t(std::find(done.begin(), done.end(), char(0)) - done.begin());
}

}  // namespace

bool solve_roots(const std::vector<Particle>& set, const std::vector<Move>& roots, fow::Color me, const MovePrior* model,
                 const SolveConfig& config, SolveSettings settings, double deadline,
                 const std::vector<TranspositionTable*>& tables, Solution& solution, SolveStats& stats) {
  const double started = steady_seconds();
  stats = SolveStats{};
  if (set.empty() || roots.empty() || !(deadline > started)) return false;

  // The tree's particles: the search set, or a weighted sample of it, heaviest first.
  std::vector<Particle> sample = set;
  const std::size_t wanted = std::size_t(std::max(config.particles, 1));
  if (sample.size() > wanted) {
    Rng rng(config.seed, 0x501FEULL + set.size());
    thin(sample, wanted, rng);
    std::stable_sort(sample.begin(), sample.end(), [](const Particle& a, const Particle& b) { return a.weight > b.weight; });
  }
  normalise(sample);

  Builder builder{sample, roots, me, model, config, std::vector<ParticleDraft>(sample.size()), {}, {}};
  const double building_until = deadline - std::clamp(kIterationShare * (deadline - started), 0.0, kMaxIterationSeconds);
  const int threads = std::max(1, std::min({config.threads, kMaxThreads, int(sample.size())}));
  const std::size_t drafted =
      in_lanes(sample.size(), threads, started + kDraftShare * (building_until - started), tables, config.pruning,
               stats.search_nodes, [&builder](std::size_t i, Searcher& searcher) { return builder.draft(i, searcher); });
  if (drafted == 0) return false;
  builder.number(drafted);
  const std::size_t answered =
      in_lanes(drafted, threads, building_until, tables, config.pruning, stats.search_nodes,
               [&builder](std::size_t i, Searcher& searcher) { return builder.answer(i, searcher); });
  double carried = 0.0;
  for (std::size_t i = 0; i < answered; ++i) carried += sample[i].weight;
  if (answered < sample.size() && (answered < kPrefixFloor || carried < kPrefixWeight)) return false;

  const SolveTree tree = builder.tree(answered);
  settings.iterations = config.iterations;
  settings.model_share = model != nullptr ? config.model_share : 0.0;
  settings.aversion = config.aversion;
  settings.tremble = config.tremble;
  settings.deadline = deadline;
  solution = solve(tree, settings);
  stats.valid = true;
  stats.particles = int(answered);
  stats.roots = int(roots.size());
  stats.nodes = int(tree.replies.size());
  stats.their_infosets = int(tree.reply_actions.size());
  stats.my_infosets = int(tree.answer_actions.size());
  stats.shared = int(std::count_if(tree.answer_actions.begin(), tree.answer_actions.end(), [](int count) { return count > 1; }));
  stats.iterations = solution.iterations;
  stats.seconds = steady_seconds() - started;
  return true;
}

}  // namespace fowsearch
