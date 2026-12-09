#include "recover.hpp"

#include <algorithm>
#include <unordered_set>

#include "attacks.hpp"

namespace fowsearch {
namespace {

using fow::Bitboard;
using fow::Color;
using fow::PieceType;
using fow::Position;
using fow::square_bb;

constexpr std::uint8_t kSideRights[2] = {fow::WHITE_OO | fow::WHITE_OOO, fow::BLACK_OO | fow::BLACK_OOO};
constexpr Bitboard kBackRanks = fow::RANK_1 | fow::RANK_8;
constexpr int kAttemptsPerTarget = 8;
constexpr int kAttackerFixes = 4;
constexpr PieceType kOfficers[4] = {fow::KNIGHT, fow::BISHOP, fow::ROOK, fow::QUEEN};

struct Hidden {
  int sq;
  PieceType type;
};

class Builder {
 public:
  Builder(const RebuildRequest& request, Rng& rng)
      : rq_(request), view_(*request.view), me_(request.me), opp_(~request.me), rng_(rng) {
    Position::from_fen("8/8/8/8/8/8/8/8 w - - 0 1", empty_);
    fog_ = ~view_.visible;
    const int up = me_ == fow::WHITE ? 8 : -8;
    const int start_rank = me_ == fow::WHITE ? 1 : 6;
    for (Bitboard pawns = view_.by_type[fow::PAWN] & view_.by_color[me_]; pawns;) {
      const int sq = fow::pop_lsb(pawns);
      const int front = sq + up;
      if (front < 0 || front > 63) continue;
      if (!(view_.visible & square_bb(front))) {
        must_occupy_ |= square_bb(front);  // a pawn that cannot advance is blocked by a piece I do not see
      } else if (view_.board[front] == 0 && fow::rank_of(sq) == start_rank &&
                 !(view_.visible & square_bb(front + up))) {
        must_occupy_ |= square_bb(front + up);
      }
      must_empty_ |= fow::pawn_attacks(me_, sq) & fog_;  // an enemy piece there would be capturable, so visible
    }
    my_rights_ = rights_now();
    for (int t = fow::PAWN; t <= fow::KING; ++t) seen_[t] = fow::popcount(view_.by_type[t] & view_.by_color[opp_]);
    for (int t = fow::PAWN; t <= fow::KING; ++t) bound_ += rq_.enemy_pool ? rq_.enemy_pool[t] : 0;
    if (bound_ <= 0) bound_ = 16;
  }

  // One candidate.  `seed` (may be null) says where the hidden enemy pieces
  // were believed to be.  False if the candidate fails the acceptance test.
  bool build(const Position* seed, Position& out) {
    hidden_.clear();
    int need[7] = {0, 0, 0, 0, 0, 0, 0};
    if (seed != nullptr) {
      take_from_seed(*seed, need);
    } else {
      take_from_pool(need);
    }
    fix_king(need);
    fix_count(need);
    Bitboard taken = 0;
    evict(need, taken);
    block_pawns(need, taken);
    for (int t = fow::KING; t >= fow::PAWN; --t) {
      for (; need[t] > 0; --need[t]) {
        const int sq = pick_square(PieceType(t), taken);
        if (sq < 0) {
          if (t == fow::KING) return false;
          continue;  // no room: the piece is dropped
        }
        hidden_.push_back({sq, PieceType(t)});
        taken |= square_bb(sq);
      }
    }
    out = assemble(seed);
    return accept(out);
  }

  // Everything visible, the forced blockers and an enemy king somewhere:
  // enough for my move list to be right even when nothing passes build().
  Position last_resort() {
    hidden_.clear();
    Bitboard taken = 0;
    int need[7] = {0, 0, 0, 0, 0, 0, 0};
    block_pawns(need, taken);
    if (seen_[fow::KING] == 0) {
      const int sq = pick_square(fow::KING, taken);
      if (sq >= 0) hidden_.push_back({sq, fow::KING});
    }
    Position p = assemble(nullptr);
    if (rq_.turn == me_) match_en_passant(p);
    return p;
  }

 private:
  std::uint8_t rights_now() const {
    const int home = me_ == fow::WHITE ? 0 : 56;
    const std::uint8_t short_right = me_ == fow::WHITE ? fow::WHITE_OO : fow::BLACK_OO;
    const std::uint8_t long_right = me_ == fow::WHITE ? fow::WHITE_OOO : fow::BLACK_OOO;
    std::uint8_t rights = rq_.my_castling & kSideRights[me_];
    if (rq_.mover_is_me && rq_.my_move != nullptr) {
      const int from = rq_.my_move->from;
      if (from == home + 4) rights = 0;
      if (from == home) rights &= std::uint8_t(~long_right);
      if (from == home + 7) rights &= std::uint8_t(~short_right);
    }
    if (view_.board[home + 4] != fow::make_piece(me_, fow::KING)) rights = 0;
    if (view_.board[home] != fow::make_piece(me_, fow::ROOK)) rights &= std::uint8_t(~long_right);
    if (view_.board[home + 7] != fow::make_piece(me_, fow::ROOK)) rights &= std::uint8_t(~short_right);
    return rights;
  }

  bool remove_hidden(PieceType type) {
    int count = 0;
    for (const Hidden& h : hidden_) count += h.type == type;
    if (count == 0) return false;
    int skip = rng_.below(count);
    for (std::size_t i = 0; i < hidden_.size(); ++i) {
      if (hidden_[i].type != type || skip-- > 0) continue;
      hidden_[i] = hidden_.back();
      hidden_.pop_back();
      return true;
    }
    return false;
  }

  void take_from_seed(const Position& seed, int* need) {
    int appeared[7] = {0, 0, 0, 0, 0, 0, 0};
    for (Bitboard b = seed.by_color[opp_]; b;) {
      const int sq = fow::pop_lsb(b);
      const PieceType type = fow::piece_type(seed.board[sq]);
      if (fog_ & square_bb(sq)) {
        hidden_.push_back({sq, type});
      } else if (view_.board[sq] != seed.board[sq]) {
        ++need[type];  // believed to stand on a square that I now see without it
      }
    }
    for (Bitboard b = view_.by_color[opp_]; b;) {
      const int sq = fow::pop_lsb(b);
      if (seed.board[sq] != view_.board[sq]) ++appeared[fow::piece_type(view_.board[sq])];
    }
    for (int t = fow::PAWN; t <= fow::KING; ++t) {
      const int same = std::min(need[t], appeared[t]);
      need[t] -= same;
      // What showed up elsewhere is one of the hidden pieces, or a promoted pawn.
      for (int left = appeared[t] - same; left > 0; --left) {
        if (!remove_hidden(PieceType(t)) && t != fow::PAWN && t != fow::KING) remove_hidden(fow::PAWN);
      }
    }
  }

  void take_from_pool(int* need) const {
    if (rq_.enemy_pool == nullptr) return;
    int pawns = rq_.enemy_pool[fow::PAWN] - seen_[fow::PAWN];
    for (const PieceType type : kOfficers) {
      const int left = rq_.enemy_pool[type] - seen_[type];
      if (left >= 0) {
        need[type] = left;
      } else {
        pawns += left;  // more of them than the pool holds: promoted pawns
      }
    }
    need[fow::PAWN] = std::max(0, pawns);
  }

  void fix_king(int* need) {
    if (seen_[fow::KING] > 0) {
      need[fow::KING] = 0;
      while (remove_hidden(fow::KING)) {
      }
      return;
    }
    int kings = need[fow::KING];
    for (const Hidden& h : hidden_) kings += h.type == fow::KING;
    if (kings == 0) need[fow::KING] = 1;
    for (; kings > 1; --kings) {
      if (need[fow::KING] > 0) {
        --need[fow::KING];
      } else {
        remove_hidden(fow::KING);
      }
    }
  }

  // Never more enemy pieces than the belief knows can be left.
  void fix_count(int* need) {
    int total = fow::popcount(view_.by_color[opp_]) + int(hidden_.size());
    for (int t = fow::PAWN; t <= fow::KING; ++t) total += need[t];
    for (; total > bound_; --total) {
      int droppable = 0;
      for (int t = fow::PAWN; t <= fow::QUEEN; ++t) droppable += need[t];
      if (droppable > 0) {
        int skip = rng_.below(droppable);
        for (int t = fow::PAWN; t <= fow::QUEEN; ++t) {
          if (skip < need[t]) {
            --need[t];
            break;
          }
          skip -= need[t];
        }
        continue;
      }
      std::vector<std::size_t> others;
      for (std::size_t i = 0; i < hidden_.size(); ++i)
        if (hidden_[i].type != fow::KING) others.push_back(i);
      if (others.empty()) return;
      const std::size_t victim = others[std::size_t(rng_.below(int(others.size())))];
      hidden_[victim] = hidden_.back();
      hidden_.pop_back();
    }
  }

  // Hidden pieces on squares the observation rules out go back to the pile.
  void evict(int* need, Bitboard& taken) {
    for (std::size_t i = 0; i < hidden_.size();) {
      const Bitboard bit = square_bb(hidden_[i].sq);
      const bool bad = (must_empty_ & bit) || (taken & bit) || (hidden_[i].type == fow::PAWN && (kBackRanks & bit));
      if (bad) {
        ++need[hidden_[i].type];
        hidden_[i] = hidden_.back();
        hidden_.pop_back();
      } else {
        taken |= bit;
        ++i;
      }
    }
  }

  void block_pawns(int* need, Bitboard& taken) {
    for (Bitboard todo = must_occupy_ & ~taken; todo;) {
      const int sq = fow::pop_lsb(todo);
      const bool pawn_ok = !(kBackRanks & square_bb(sq));
      PieceType type = fow::NO_PIECE_TYPE;
      if (pawn_ok && need[fow::PAWN] > 0) {
        type = fow::PAWN;
      } else {
        const int first = rng_.below(4);
        for (int i = 0; i < 4 && type == fow::NO_PIECE_TYPE; ++i)
          if (need[kOfficers[(first + i) & 3]] > 0) type = kOfficers[(first + i) & 3];
      }
      if (type != fow::NO_PIECE_TYPE) {
        --need[type];
      } else {
        std::vector<std::size_t> movable;
        for (std::size_t i = 0; i < hidden_.size(); ++i) {
          const Hidden& h = hidden_[i];
          if (h.type == fow::KING || (must_occupy_ & square_bb(h.sq)) || (h.type == fow::PAWN && !pawn_ok)) continue;
          movable.push_back(i);
        }
        if (movable.empty()) {
          type = pawn_ok ? fow::PAWN : fow::KNIGHT;  // invent a blocker rather than give up
        } else {
          const std::size_t chosen = movable[std::size_t(rng_.below(int(movable.size())))];
          type = hidden_[chosen].type;
          taken &= ~square_bb(hidden_[chosen].sq);
          hidden_[chosen] = hidden_.back();
          hidden_.pop_back();
        }
      }
      hidden_.push_back({sq, type});
      taken |= square_bb(sq);
    }
  }

  // A free fogged square, likelier near the enemy's own back rank.
  int pick_square(PieceType type, Bitboard taken) {
    Bitboard free = fog_ & ~must_empty_ & ~taken;
    if (type == fow::PAWN) free &= ~kBackRanks;
    if (!free) return -1;
    double total = 0.0;
    double weight[64];
    int squares[64];
    int count = 0;
    for (Bitboard b = free; b;) {
      const int sq = fow::pop_lsb(b);
      const int depth = opp_ == fow::BLACK ? fow::rank_of(sq) : 7 - fow::rank_of(sq);  // 7 = enemy back rank
      const double w = type == fow::KING ? 1.0 + depth * depth : 1.0 + depth;
      squares[count] = sq;
      weight[count++] = w;
      total += w;
    }
    double pick = rng_.uniform() * total;
    for (int i = 0; i < count; ++i) {
      pick -= weight[i];
      if (pick < 0.0) return squares[i];
    }
    return squares[count - 1];
  }

  Position assemble(const Position* seed) {
    Position p = empty_;
    for (Bitboard b = view_.by_color[0] | view_.by_color[1]; b;) {
      const int sq = fow::pop_lsb(b);
      p.put_piece(sq, fow::piece_color(view_.board[sq]), fow::piece_type(view_.board[sq]));
    }
    for (const Hidden& h : hidden_) p.put_piece(h.sq, opp_, h.type);
    p.turn = std::uint8_t(rq_.turn);
    std::uint8_t theirs = seed != nullptr ? std::uint8_t(seed->castling & kSideRights[opp_])
                                          : (rng_.below(2) ? kSideRights[opp_] : std::uint8_t(0));
    const int home = opp_ == fow::WHITE ? 0 : 56;
    if (p.board[home + 4] != fow::make_piece(opp_, fow::KING)) theirs = 0;
    if (p.board[home] != fow::make_piece(opp_, fow::ROOK))
      theirs &= std::uint8_t(~(opp_ == fow::WHITE ? fow::WHITE_OOO : fow::BLACK_OOO));
    if (p.board[home + 7] != fow::make_piece(opp_, fow::ROOK))
      theirs &= std::uint8_t(~(opp_ == fow::WHITE ? fow::WHITE_OO : fow::BLACK_OO));
    p.castling = std::uint8_t(my_rights_ | theirs);
    p.ep = fow::NO_SQUARE;
    if (rq_.turn != me_ && rq_.my_move != nullptr) {  // my double step can be taken en passant
      const int from = rq_.my_move->from, to = rq_.my_move->to;
      const bool pawn = p.board[to] == fow::make_piece(me_, fow::PAWN);
      if (pawn && (to - from == 16 || from - to == 16)) p.ep = std::uint8_t((from + to) / 2);
    }
    p.halfmove = seed != nullptr ? std::min(seed->halfmove, fow::FIFTY_MOVE_HALFMOVES - 1) : 0;
    p.ply = rq_.ply;
    p.hash = p.compute_hash();
    return p;
  }

  // On my turn the observation may only be explained by an en-passant chance.
  bool match_en_passant(Position& p) const {
    if (view_.matches(p, me_)) return true;
    const Bitboard rank = me_ == fow::WHITE ? fow::RANK_5 : fow::RANK_4;
    const int behind = me_ == fow::WHITE ? 8 : -8;
    for (Bitboard pawns = view_.by_type[fow::PAWN] & view_.by_color[opp_] & rank; pawns;) {
      const int target = fow::pop_lsb(pawns) + behind;
      if (!(view_.visible & square_bb(target)) || view_.board[target] != 0) continue;
      p.ep = std::uint8_t(target);
      if (view_.matches(p, me_)) return true;
    }
    p.ep = fow::NO_SQUARE;
    return false;
  }

  bool accept(Position& p) {
    if (rq_.turn == me_ ? !match_en_passant(p) : !view_.matches(p, me_)) return false;
    for (int fixes = 0; p.king_capturable(); ++fixes) {
      // On my turn that means I attack their king: nothing hidden can change it.
      if (rq_.turn == me_ || fixes == kAttackerFixes) return false;
      const int king = p.king_square(me_);
      if (king == fow::NO_SQUARE) return false;
      Bitboard attackers = attackers_of(p, opp_, king);
      if (attackers & ~fog_) return false;  // a piece I see attacks my king
      while (attackers) {  // an invented piece does: put it somewhere else
        const int sq = fow::pop_lsb(attackers);
        const PieceType type = fow::piece_type(p.board[sq]);
        p.remove_piece(sq);
        if (must_occupy_ & square_bb(sq)) {
          const bool pawn_ok = !(kBackRanks & square_bb(sq));
          p.put_piece(sq, opp_, type != fow::PAWN && pawn_ok ? fow::PAWN : fow::KNIGHT);
          if (type == fow::KING) return false;
        } else {
          const int to = pick_square(type, (p.occupied() & fog_) | square_bb(sq));
          if (to < 0) return false;
          p.put_piece(to, opp_, type);
        }
      }
      p.castling = std::uint8_t(p.castling & kSideRights[me_]);  // pieces moved: forget the enemy's rights
      p.hash = p.compute_hash();
      if (!view_.matches(p, me_)) return false;
    }
    return p.has_moves();
  }

  const RebuildRequest& rq_;
  const View& view_;
  Color me_, opp_;
  Rng& rng_;
  Position empty_;
  Bitboard fog_ = 0, must_occupy_ = 0, must_empty_ = 0;
  std::uint8_t my_rights_ = 0;
  int seen_[7] = {0, 0, 0, 0, 0, 0, 0};
  int bound_ = 0;
  std::vector<Hidden> hidden_;
};

// The position a parent particle turns into by the unexplained ply.
Position seed_from(const RebuildRequest& rq, const Position& parent, Rng& rng) {
  Position child = parent;
  if (rq.mover_is_me) {
    if (rq.my_move != nullptr && child.is_pseudo_legal(*rq.my_move)) child.make(*rq.my_move);
    return child;
  }
  if (child.side_to_move() == rq.me) return child;
  fow::Move moves[fow::MAX_MOVES];
  double probability[fow::MAX_MOVES];
  const int count = child.gen_moves(moves);
  if (count == 0) return child;
  move_probabilities(*rq.prior, rq.prior_floor, child, moves, count, probability);
  double pick = rng.uniform();
  int chosen = count - 1;
  for (int i = 0; i < count; ++i) {
    pick -= probability[i];
    if (pick < 0.0) {
      chosen = i;
      break;
    }
  }
  child.make(moves[chosen]);
  return child;
}

}  // namespace

RebuildResult rebuild_from_observation(const RebuildRequest& rq, Rng& rng) {
  RebuildResult result;
  Builder builder(rq, rng);
  const bool have_parents = rq.parents != nullptr && !rq.parents->empty() && rq.prior != nullptr;
  std::vector<double> cumulative;
  if (have_parents) {
    double total = 0.0;
    for (const Particle& parent : *rq.parents) cumulative.push_back(total += parent.weight);
  }
  const int target = std::max(1, rq.target);
  const int attempts = kAttemptsPerTarget * target + 64;
  std::unordered_set<std::uint64_t> seen;
  for (int attempt = 0; attempt < attempts && int(result.particles.size()) < target; ++attempt) {
    Position candidate;
    // Guided by an earlier particle while that works; from the bare material
    // count when there is none or it keeps failing.
    const bool guided = have_parents && (attempt < attempts / 2 || !result.particles.empty());
    bool ok;
    if (guided) {
      const double pick = rng.uniform() * cumulative.back();
      const std::size_t index =
          std::size_t(std::lower_bound(cumulative.begin(), cumulative.end(), pick) - cumulative.begin());
      const Position seed = seed_from(rq, (*rq.parents)[std::min(index, cumulative.size() - 1)].pos, rng);
      ok = builder.build(&seed, candidate);
    } else {
      ok = builder.build(nullptr, candidate);
    }
    if (!ok) continue;
    if (candidate.ep != fow::NO_SQUARE && !candidate.ep_capturable()) candidate.ep = fow::NO_SQUARE;
    if (!seen.insert(candidate.repetition_key()).second) continue;
    result.particles.push_back({candidate, 1.0});
  }
  if (result.particles.empty()) {
    result.consistent = false;
    result.particles.push_back({builder.last_resort(), 1.0});
  }
  const double weight = 1.0 / double(result.particles.size());
  for (Particle& particle : result.particles) particle.weight = weight;
  return result;
}

}  // namespace fowsearch
