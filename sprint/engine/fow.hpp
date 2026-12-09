// Fog-of-War chess rules for the course arena, written to agree exactly with
// starter/referee.py running on python-chess 1.11.2.
//
//   * Moves are pseudo-legal chess moves: nothing about check is ever tested.
//   * Castling is the king moving e1g1/e1c1/e8g8/e8c8; it needs the right, the
//     own rook on its corner and empty squares in between, and no attack test.
//   * A side wins when it is to move and attacks the enemy king's square.
//
// C++17, no dependencies.  Squares are 0..63 with a1 = 0, b1 = 1, ..., h8 = 63,
// the order of the referee's board and observation strings.
#ifndef FOW_ENGINE_FOW_HPP
#define FOW_ENGINE_FOW_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace fow {

using Bitboard = std::uint64_t;

enum Color : std::uint8_t { WHITE = 0, BLACK = 1 };
enum PieceType : std::uint8_t { NO_PIECE_TYPE = 0, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum CastlingRight : std::uint8_t { WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8 };

constexpr int NO_SQUARE = 64;
// Enough for every position with material reachable from the start position
// (the known maximum is 218 moves); gen_moves does not check the bound.
// from_fen does not validate material: a made-up position with ~25 queens
// exceeds it and overflows the caller's buffer.
constexpr int MAX_MOVES = 256;
constexpr int DEFAULT_MAX_PLIES = 10000;  // referee.run_match default
constexpr int ARENA_MAX_PLIES = 1000;  // starter README: "Games that reach 1,000 plies end as rated draws"
constexpr int FIFTY_MOVE_HALFMOVES = 100;
constexpr int REPETITION_LIMIT = 3;

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_H = FILE_A << 7;
constexpr Bitboard RANK_1 = 0xFFULL;
constexpr Bitboard RANK_3 = RANK_1 << 16;
constexpr Bitboard RANK_4 = RANK_1 << 24;
constexpr Bitboard RANK_5 = RANK_1 << 32;
constexpr Bitboard RANK_6 = RANK_1 << 40;
constexpr Bitboard RANK_8 = RANK_1 << 56;

constexpr Color operator~(Color c) { return Color(c ^ 1); }
constexpr Bitboard square_bb(int sq) { return Bitboard(1) << sq; }
constexpr int file_of(int sq) { return sq & 7; }
constexpr int rank_of(int sq) { return sq >> 3; }
inline int lsb(Bitboard b) { return __builtin_ctzll(b); }
inline int popcount(Bitboard b) { return __builtin_popcountll(b); }
inline int pop_lsb(Bitboard& b) {
  const int sq = lsb(b);
  b &= b - 1;
  return sq;
}

// Mailbox piece code: 0 is an empty square, otherwise (color << 3) | type.
constexpr std::uint8_t make_piece(Color c, PieceType t) { return std::uint8_t((c << 3) | t); }
constexpr Color piece_color(std::uint8_t piece) { return Color(piece >> 3); }
constexpr PieceType piece_type(std::uint8_t piece) { return PieceType(piece & 7); }
char piece_char(std::uint8_t piece);  // "PNBRQK" / "pnbrqk", '-' for empty

// Builds the attack and hashing tables.  It runs automatically before main();
// call it yourself only if you use the engine from another static initializer.
void init();

namespace detail {
struct Magic {
  Bitboard mask;
  Bitboard factor;
  const Bitboard* table;
  unsigned shift;
};
extern Magic ROOK_MAGIC[64];
extern Magic BISHOP_MAGIC[64];
extern Bitboard KNIGHT_ATTACKS[64];
extern Bitboard KING_ATTACKS[64];
extern Bitboard PAWN_ATTACKS[2][64];
}  // namespace detail

inline Bitboard rook_attacks(int sq, Bitboard occupied) {
  const detail::Magic& m = detail::ROOK_MAGIC[sq];
  return m.table[((occupied & m.mask) * m.factor) >> m.shift];
}
inline Bitboard bishop_attacks(int sq, Bitboard occupied) {
  const detail::Magic& m = detail::BISHOP_MAGIC[sq];
  return m.table[((occupied & m.mask) * m.factor) >> m.shift];
}
inline Bitboard knight_attacks(int sq) { return detail::KNIGHT_ATTACKS[sq]; }
inline Bitboard king_attacks(int sq) { return detail::KING_ATTACKS[sq]; }
// Squares attacked by a pawn of the given color standing on sq.
inline Bitboard pawn_attacks(Color c, int sq) { return detail::PAWN_ATTACKS[c][sq]; }

struct Move {
  std::uint8_t from = 0;
  std::uint8_t to = 0;
  std::uint8_t promo = 0;  // 0 or KNIGHT..QUEEN

  constexpr Move() = default;
  constexpr Move(int from_sq, int to_sq, int promotion = 0)
      : from(std::uint8_t(from_sq)), to(std::uint8_t(to_sq)), promo(std::uint8_t(promotion)) {}

  constexpr bool is_null() const { return from == to; }
  friend constexpr bool operator==(Move a, Move b) { return a.from == b.from && a.to == b.to && a.promo == b.promo; }
  friend constexpr bool operator!=(Move a, Move b) { return !(a == b); }

  // "e2e4" / "e7e8q", NUL-terminated; returns the length (4 or 5).
  int to_uci(char out[6]) const;
  std::string uci() const;
  // Accepts exactly [a-h][1-8][a-h][1-8][qrbn]? with distinct squares.
  static bool parse(const char* text, std::size_t length, Move& out);
  static bool parse(const std::string& text, Move& out) { return parse(text.data(), text.size(), out); }
};

struct Position {
  Bitboard by_type[7];  // indexed by PieceType; [0] is unused and stays 0
  Bitboard by_color[2];
  std::uint64_t hash;  // Zobrist of placement, turn and castling rights (not en passant)
  std::uint8_t board[64];
  std::uint8_t turn;  // Color
  // CastlingRight bits, tracked like python-chess castling_rights during a game:
  // a right implies the rook on its corner and the king at home -- except that a
  // king captured *by a king* on its home square keeps its (useless) rights.
  std::uint8_t castling;
  std::uint8_t ep;  // python-chess ep_square (set by every double push) or NO_SQUARE
  std::int32_t halfmove;
  std::int32_t ply;  // moves made since the game started (len(board.move_stack))

  static Position startpos();
  // Standard FEN, at most one king per side, en-passant square on rank 3 or 6.
  // Castling flags are kept only if the king and rook stand on their home
  // squares (python-chess clean_castling_rights); the move number is ignored.
  static bool from_fen(const std::string& fen, Position& out);

  Bitboard occupied() const { return by_color[WHITE] | by_color[BLACK]; }
  Bitboard pieces(Color c, PieceType t) const { return by_color[c] & by_type[t]; }
  Color side_to_move() const { return Color(turn); }
  int king_square(Color c) const;  // NO_SQUARE if that king is gone

  // Pseudo-legal moves of the side to move; returns the count (<= MAX_MOVES).
  int gen_moves(Move* out) const { return gen_moves_as(Color(turn), true, out); }
  // The moves `side` would have if it were to move.  keep_ep = false drops the
  // en-passant square, which is what the referee does for the side not to move.
  int gen_moves_as(Color side, bool keep_ep, Move* out) const;
  bool has_moves() const;  // gen_moves(...) > 0, without generating
  bool is_pseudo_legal(Move m) const;

  // Plays a pseudo-legal move (anything else is undefined behaviour).
  void make(Move m);
  // The side to move passes.  Not a move of the game: for searches that ask what the other
  // side would do with two moves in a row.
  void pass();

  // sq must be a real square (0..63): never pass king_square() of a missing
  // king (NO_SQUARE) here, the attack tables have no entry for it.
  bool attacked_by(Color by, int sq) const;
  // The side to move attacks the enemy king's square, or that king is missing.
  bool king_capturable() const;

  // referee.observation(): own pieces, every square the side could move to, and
  // the pawn it could take en passant.  '?' marks squares outside that set.
  Bitboard visible_mask(Color side) const;
  void observation(Color side, char out[65]) const;
  void board_string(char out[65]) const;

  // referee.position_key(): placement, turn, castling rights and the en-passant
  // square only when a pseudo-legal en-passant capture exists.
  bool ep_capturable() const;
  std::uint64_t repetition_key() const;
  bool same_repetition_position(const Position& other) const;  // exact, no hashing
  std::string repetition_key_string() const;  // "<board>/<w|b>/<KQkq|->/<ep|->"

  std::uint64_t compute_hash() const;  // `hash` recomputed from scratch
  void put_piece(int sq, Color c, PieceType t);
  void remove_piece(int sq);
};

static_assert(std::is_trivially_copyable<Position>::value, "Position must stay a plain value type");

enum class Result : std::uint8_t { NONE, WHITE_WINS, BLACK_WINS, DRAW };
enum class Reason : std::uint8_t {
  NONE,
  KING_CAPTURABLE,
  THREEFOLD_REPETITION,
  FIFTY_MOVE_RULE,
  NO_LEGAL_MOVES,
  MOVE_LIMIT,
};

struct Outcome {
  Result result = Result::NONE;
  Reason reason = Reason::NONE;

  constexpr bool over() const { return result != Result::NONE; }
  const char* result_string() const;  // "1-0", "0-1", "1/2-1/2" or "*"
  const char* reason_string() const;  // the referee's reason text, "" if not over
};

// A position plus the history needed for the repetition rule, following the
// referee's game loop: check outcome(), then push() the chosen move.
class Game {
 public:
  explicit Game(const Position& start = Position::startpos(), int max_plies = DEFAULT_MAX_PLIES);

  // The reference is invalidated by the next push() or pop(); copy the
  // Position if it has to outlive one.
  const Position& position() const { return positions_.back(); }
  int max_plies() const { return max_plies_; }
  void push(Move m);
  void pop();  // undo the last push

  // How often the current position has occurred so far, itself included.
  int repetitions() const;
  // referee.outcome(): king capturable, threefold, 50-move rule, no moves.
  Outcome rules_outcome() const;
  // rules_outcome(), then the game loop's "Move limit reached" draw.
  Outcome outcome() const;

 private:
  std::vector<Position> positions_;
  std::vector<std::uint64_t> keys_;
  int max_plies_;
};

}  // namespace fow

#endif  // FOW_ENGINE_FOW_HPP
