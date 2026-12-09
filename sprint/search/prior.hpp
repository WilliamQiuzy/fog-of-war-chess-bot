// How likely the side to move is to play each of its moves.  The belief uses it
// to weight opponent moves, the search to model an opponent that does not know
// it is attacked.  One call covers every move of one position, so a learned
// model can answer with a single forward pass.
#ifndef FOW_SEARCH_PRIOR_HPP
#define FOW_SEARCH_PRIOR_HPP

#include <cmath>
#include <memory>

#include "../engine/fow.hpp"
#include "eval.hpp"

namespace fowsearch {

class MovePrior {
 public:
  virtual ~MovePrior() = default;
  // moves[0..count) are the pseudo-legal moves of the side to move in `pos`, in
  // gen_moves order.  Writes one non-negative, not necessarily normalised weight
  // per move; the caller normalises.  Must be safe to call from several threads.
  virtual void weights(const fow::Position& pos, const fow::Move* moves, int count, float* out) const = 0;
  // True lets callers skip the call and use 1 / count.
  virtual bool is_uniform() const { return false; }
  // True if one call costs enough for a large belief to share the calls out between threads.
  virtual bool is_costly() const { return false; }
  // A model may have a slower, better answer that a belief can afford for a few positions only: the ones
  // that carry most of its weight.  By default there is none and the closer look is the ordinary one.
  virtual bool looks_closely() const { return false; }
  virtual void weights_closely(const fow::Position& pos, const fow::Move* moves, int count, float* out) const {
    weights(pos, moves, count, out);
  }
  // A model may hold several hypotheses about who the mover is (teams it knows).  For each of them, the
  // weights of the moves as weights() gives them: out[h * count + i].  A belief adds up, hypothesis by
  // hypothesis, how likely what it then observes was (Belief::evidence).  None by default.
  virtual int hypotheses() const { return 0; }
  virtual void weights_under_each(const fow::Position&, const fow::Move*, int, float*) const {}
};

class UniformPrior final : public MovePrior {
 public:
  void weights(const fow::Position&, const fow::Move*, int count, float* out) const override {
    for (int i = 0; i < count; ++i) out[i] = 1.0f;
  }
  bool is_uniform() const override { return true; }
};

// True if `m`, played by the side to move in `p`, leaves the other side's king
// attacked (a move that takes that king does not count).  Works out the attack
// from the bitboards as they will be, without playing the move; castling and
// en passant, which move a second piece, are played.
inline bool gives_check(const fow::Position& p, fow::Move m) {
  const fow::Color mover = p.side_to_move();
  const int king = p.king_square(~mover);
  if (king == fow::NO_SQUARE || m.to == king) return false;
  const fow::PieceType moving = fow::piece_type(p.board[m.from]);
  const bool castles = moving == fow::KING && (m.to - m.from == 2 || m.from - m.to == 2);
  const bool en_passant = moving == fow::PAWN && p.board[m.to] == 0 && ((m.from ^ m.to) & 7);
  if (castles || en_passant) {
    fow::Position after = p;
    after.make(m);
    return after.attacked_by(mover, king);
  }
  const fow::Bitboard to = fow::square_bb(m.to);
  const fow::Bitboard occupied = (p.occupied() & ~fow::square_bb(m.from)) | to;
  const fow::Bitboard others = p.by_color[mover] & ~fow::square_bb(m.from);  // the mover's pieces that stay put
  const fow::PieceType arrived = m.promo ? fow::PieceType(m.promo) : moving;
  const auto of_type = [&](fow::PieceType type) {
    return (p.by_type[type] & others) | (arrived == type ? to : fow::Bitboard(0));
  };
  const fow::Bitboard queens = of_type(fow::QUEEN);
  return ((fow::pawn_attacks(~mover, king) & of_type(fow::PAWN)) | (fow::knight_attacks(king) & of_type(fow::KNIGHT)) |
          (fow::king_attacks(king) & of_type(fow::KING)) |
          (fow::bishop_attacks(king, occupied) & (of_type(fow::BISHOP) | queens)) |
          (fow::rook_attacks(king, occupied) & (of_type(fow::ROOK) | queens))) != 0;
}

// A simple model of what real opponents prefer: a capture (en passant
// included) is `capture_weight` times as likely as a quiet move, and a move
// that leaves the other king attacked `check_weight` times; a capture with
// check gets both.  In arena games opponents take pieces and give check far
// more often than a uniformly random mover would.  Castling is `castle_weight`
// times as likely: among the moves the other side cannot see, teams rated 1850+
// castle about twenty times as often as their other quiet moves of equal worth.
class TacticalPrior final : public MovePrior {
 public:
  TacticalPrior(double capture_weight, double check_weight, double castle_weight = 1.0)
      : capture_(float(capture_weight)), check_(float(check_weight)), castle_(float(castle_weight)) {}
  void weights(const fow::Position& pos, const fow::Move* moves, int count, float* out) const override {
    for (int i = 0; i < count; ++i) {
      const fow::Move m = moves[i];
      const fow::PieceType moving = fow::piece_type(pos.board[m.from]);
      const bool en_passant = pos.board[m.to] == 0 && moving == fow::PAWN && ((m.from ^ m.to) & 7);
      float weight = pos.board[m.to] != 0 || en_passant ? capture_ : 1.0f;
      if (check_ != 1.0f && gives_check(pos, m)) weight *= check_;
      if (castle_ != 1.0f && moving == fow::KING && (m.to - m.from == 2 || m.from - m.to == 2)) weight *= castle_;
      out[i] = weight;
    }
  }
  bool is_uniform() const override { return capture_ == 1.0f && check_ == 1.0f && castle_ == 1.0f; }

 private:
  float capture_, check_, castle_;
};

// An opponent with a purpose.  TacticalPrior's mover puts its pieces anywhere; real ones point
// theirs at ours, and a belief built on the former understates how often the reply to our move
// wins material (measured on our own games: about half as often as it happens).  Here a move
// is, on top of the capture and check factors, exp(strength * d / 100) times likelier than one
// that leaves the mover d centipawns worse off by the tuned evaluation of the position after it.
class EvalPrior final : public MovePrior {
 public:
  EvalPrior(std::shared_ptr<const EvalWeights> weights, double strength, double capture_weight, double check_weight,
            double castle_weight = 1.0)
      : weights_(std::move(weights)), strength_(strength), tactical_(capture_weight, check_weight, castle_weight) {}

  void weights(const fow::Position& pos, const fow::Move* moves, int count, float* out) const override {
    tactical_.weights(pos, moves, count, out);
    int score[fow::MAX_MOVES];
    int best = -kInfinity;
    for (int i = 0; i < count; ++i) {
      fow::Position after = pos;
      after.make(moves[i]);
      score[i] = -evaluate_tuned(after, *weights_);  // the evaluation speaks for the side now to move
      if (score[i] > best) best = score[i];
    }
    for (int i = 0; i < count; ++i) out[i] *= float(std::exp(strength_ * (score[i] - best) / 100.0));
  }

  bool is_costly() const override { return true; }  // an evaluation per move

 private:
  std::shared_ptr<const EvalWeights> weights_;
  double strength_;
  TacticalPrior tactical_;
};

// Normalised probabilities of the moves of `pos`.  `floor` mixes in that much
// of the uniform distribution so that a model can never rule a move out; a
// prior that returns nothing usable degrades to uniform.
inline void move_probabilities(const MovePrior& prior, double floor, const fow::Position& pos, const fow::Move* moves,
                               int count, double* out, bool closely = false) {
  const double uniform = count > 0 ? 1.0 / count : 0.0;
  if (prior.is_uniform()) {
    for (int i = 0; i < count; ++i) out[i] = uniform;
    return;
  }
  float raw[fow::MAX_MOVES];
  if (closely) {
    prior.weights_closely(pos, moves, count, raw);
  } else {
    prior.weights(pos, moves, count, raw);
  }
  double total = 0.0;
  for (int i = 0; i < count; ++i) {
    const double w = raw[i] > 0.0f ? double(raw[i]) : 0.0;  // also maps NaN to 0
    out[i] = w;
    total += w;
  }
  if (!(total > 0.0) || total > 1e300) {
    for (int i = 0; i < count; ++i) out[i] = uniform;
    return;
  }
  for (int i = 0; i < count; ++i) out[i] = (1.0 - floor) * out[i] / total + floor * uniform;
}

}  // namespace fowsearch

#endif  // FOW_SEARCH_PRIOR_HPP
