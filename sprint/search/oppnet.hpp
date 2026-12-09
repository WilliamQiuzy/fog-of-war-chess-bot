// A learned model of the other side's move: P(move | position), fitted to what ladder teams played.
//
// The belief has to guess the moves it does not see.  The hand-written models (prior.hpp) are barely better
// than a uniform guess there; this one is a small network over the whole position, cheap enough to run once
// per particle.  The same code turns a position into the network's input when the fitting data is written
// (game_tokens) and when the belief asks (NetPrior), so the two cannot drift apart.
//
// Input: one token per piece, seen from the mover's side of the board (its own back rank first, as in
// features.hpp).  A token says which square, which piece, whose, and whether the side it does not belong to
// sees it — the mover does not know what it does not see, and what the other side sees of the mover's pieces
// is what it will react to.  Four more tokens carry the castling rights.
// Output: one score per (from, to) pair, again from the mover's side; promotions share their pair's score.
#ifndef FOW_SEARCH_OPPNET_HPP
#define FOW_SEARCH_OPPNET_HPP

#include <cstdint>
#include <memory>
#include <vector>

#include "../engine/fow.hpp"
#include "eval.hpp"
#include "prior.hpp"

namespace fowsearch {

constexpr int kOppCodes = 24;                    // 6 piece types x (mover's | other's) x (seen by the other side or not)
// A model may also be told, piece by piece, whether the side it does not belong to attacks it and whether its own
// side guards it (what a plain sum over pieces cannot work out for itself): four times the codes.
constexpr int kOppRelationCodes = 4 * kOppCodes;
constexpr int kOppPieceTokens = 64 * kOppCodes;
constexpr int kOppTokens = kOppPieceTokens + 4;  // + castling: mover's short, mover's long, other's short, other's long
constexpr int kOppRelationTokens = 64 * kOppRelationCodes + 4;
constexpr int kOppMaxTokens = 36;                // 32 pieces and 4 rights
constexpr int kOppClasses = 64 * 64;
constexpr int kOppMaxLegal = 128;                // distinct (from, to) pairs kept per position in the fitting data
// What the mover remembers: a piece of the other side that the mover has seen where it stands at some earlier
// turn since that piece last moved, or that took one of the mover's pieces there.  A strong bot aims at such
// pieces without seeing them, which the "seen" bit of a token cannot say.  One more token per remembered piece.
constexpr int kOppMemoryTokens = 64 * 6;         // square (from the mover's side) x piece type
constexpr int kOppMaxMemory = 16;                // per row of the fitting data, padded with -1
constexpr int kOppMaxWidth = 1024;               // of a hidden layer

// The tokens of `p` for its side to move; returns how many (at most kOppMaxTokens).  With `relations` a piece's
// code grows by kOppCodes if the other colour attacks its square and by 2 * kOppCodes if its own colour guards
// it, squares are spaced kOppRelationCodes apart and the castling tokens follow at 64 * kOppRelationCodes.
int opp_tokens(const fow::Position& p, std::int16_t* out, bool relations = false);

// The (from, to) class of a move of `mover`.
inline int opp_class(fow::Color mover, fow::Move m) {
  const int flip = mover == fow::WHITE ? 0 : 56;
  return (m.from ^ flip) * 64 + (m.to ^ flip);
}

// Fitting data for a game given as moves from the start position, one row per position before a move:
//   tokens   kOppMaxTokens per row, padded with -1
//   history  4 per row, squares from the mover's side or -1: the mover's previous move (from, to) and the
//            other side's last move (from, to)
//   legal    kOppMaxLegal per row: the distinct (from, to) classes of the mover's moves, padded with 0xFFFF
//   flags    kOppMaxLegal per row: bit 0 the other side would observe exactly what it observes after the move
//            played (the moves a belief cannot tell from it), bit 1 a capture, bit 2 leaves the other king attacked,
//            bit 3 newly attacks a knight, bishop, rook or queen that the mover remembers (see kOppMemoryTokens),
//            bit 4 newly attacks one it neither remembers nor sees
//   hand     kOppMaxLegal per row: the weight EvalPrior gives the class (only if `weights` is not null)
//   counts   classes in the row (0 for a position with more than kOppMaxLegal)
//   played   index of the move played in `legal` (-1 if the row was skipped)
//   quiet    1 if the move played left the other side's observation as it was
//   memory   kOppMaxMemory per row (only if not null): the pieces the mover remembers, as
//            (square from the mover's side) * 6 + piece type - 1, padded with -1
// Returns the number of rows (at most `capacity`), or -1 for a move that cannot be played.
int game_tokens(const char* ucis, const MovePrior* hand_prior, std::int16_t* tokens, std::int16_t* history,
                std::uint16_t* legal, std::uint8_t* flags, float* hand, std::int16_t* counts, std::int16_t* played,
                std::uint8_t* quiet, int capacity, bool relations = false, std::int16_t* memory = nullptr);

// The network: tokens -> sum of embeddings -> ReLU -> dense -> ReLU -> one score per class.
struct OppNet {
  int first = 0, second = 0;   // widths of the two hidden layers
  bool relations = false;      // its input has the attacked / guarded codes
  std::vector<float> embed;    // kOppTokens (or kOppRelationTokens) x first
  std::vector<float> bias1;    // first
  std::vector<float> dense;    // first x second: for each unit of the first layer, what it adds to the second
  std::vector<float> bias2;    // second
  std::vector<float> out;      // kOppClasses x second
  std::vector<float> bias_out; // kOppClasses

  // Number of floats a flat weight file holds for these widths: the arrays above in that order, the dense
  // layer as second x first (row per output unit, the way it is trained).
  static std::size_t flat_size(int first, int second, bool relations = false);
  // Reads the flat layout; false if `count` does not match the widths (it also tells which input the model has).
  bool load(const float* flat, std::size_t count, int first_width, int second_width);
  // Scores of the given classes for the position (natural-log odds, any offset).  `context`, if given, is
  // `first` numbers added to the first layer before it fires: who the mover is, as a model fitted with the
  // teams' names learned to read it (train_opp.py --teams).
  void scores(const fow::Position& p, const int* classes, int count, float* out_scores,
              const float* context = nullptr) const;
  // The same under each of `n` contexts (rows of `contexts`, `first` numbers each): out[c * count + i].
  void scores_under_each(const fow::Position& p, const int* classes, int count, const float* contexts, int n,
                         float* out_scores) const;
};

// A larger model of the same thing: a small transformer over the piece tokens (train_opp.py, PieceModel).  It is
// some fifty times the work of OppNet and clearly the better guess (attention sees which piece bears on which),
// so the belief asks it only about the particles that carry most of its weight.
struct OppFormer {
  struct Block {
    std::vector<float> norm1_w, norm1_b;   // width
    std::vector<float> query, key, value;  // width x width each, stored input-major (see OppNet::dense)
    std::vector<float> query_b, key_b, value_b;
    std::vector<float> mix, mix_b;         // the attention's output projection, width x width, input-major
    std::vector<float> norm2_w, norm2_b;
    std::vector<float> up, up_b;           // width -> inner, input-major
    std::vector<float> down, down_b;       // inner -> width, input-major
  };
  int width = 0, heads = 0, inner = 0, key_width = 0;
  std::vector<float> embed;                // kOppTokens x width
  std::vector<Block> blocks;
  std::vector<float> norm_w, norm_b;
  std::vector<float> origin, origin_b;     // width -> key_width, input-major: the moving piece
  std::vector<float> onto, onto_b;         // width -> key_width, input-major: what stands on the target square
  std::vector<float> square;               // 64 x key_width: the target square itself

  static std::size_t flat_size(int width, int layers, int inner, int key_width);
  // The flat layout written by train_opp.py (PieceModel.flat); false if `count` does not fit the sizes.
  bool load(const float* flat, std::size_t count, int width_, int layers, int heads_, int inner_, int key_width_);
  // Scores of the given moves of the side to move in `p` (natural-log odds, any offset).
  void scores(const fow::Position& p, const fow::Move* moves, int count, float* out_scores) const;
};

// The network as the belief's opponent model.  A move's weight is exp(sharpness * score), times
// `under_promotion` for a promotion to less than a queen (they share the queen's class).
class NetPrior final : public MovePrior {
 public:
  NetPrior(std::shared_ptr<const OppNet> net, double sharpness = 1.0, double under_promotion = 0.03,
           std::shared_ptr<const OppFormer> former = nullptr, std::vector<float> context = {},
           std::shared_ptr<const std::vector<float>> teams = nullptr)
      : net_(std::move(net)), former_(std::move(former)), sharpness_(float(sharpness)),
        under_promotion_(float(under_promotion)), context_(std::move(context)), teams_(std::move(teams)) {}
  // The teams the network knows by name (rows of its first width, the last one "anybody else"), if it was given them.
  int hypotheses() const override {
    return teams_ != nullptr && net_->first > 0 ? int(teams_->size()) / net_->first : 0;
  }
  void weights_under_each(const fow::Position& pos, const fow::Move* moves, int count, float* out) const override;
  void weights(const fow::Position& pos, const fow::Move* moves, int count, float* out) const override;
  // The same from the larger model, if there is one (the belief asks this for its heaviest particles).
  void weights_closely(const fow::Position& pos, const fow::Move* moves, int count, float* out) const override;
  bool looks_closely() const override { return former_ != nullptr; }
  bool is_costly() const override { return true; }

 private:
  void finish(const fow::Move* moves, int count, float* scores, float* out) const;
  std::shared_ptr<const OppNet> net_;
  std::shared_ptr<const OppFormer> former_;
  float sharpness_, under_promotion_;
  std::vector<float> context_;  // empty, or the network's `first` numbers saying who the mover is
  std::shared_ptr<const std::vector<float>> teams_;  // null, or one such vector per team it knows
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_OPPNET_HPP
