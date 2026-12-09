#include "fow_selftest.hpp"

#include <map>

#include "fow.hpp"

namespace fow {
namespace selftest {
namespace {

constexpr int MAX_GAME_PLIES = 400;
constexpr int ROOK_STEPS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
constexpr int BISHOP_STEPS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
const char* const SETUPS[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    "4k3/PPPPPPPP/8/8/8/8/pppppppp/4K3 w - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
};

// Slow reference for the magic tables: walk each ray until a blocker.
Bitboard walk(int sq, Bitboard occupied, const int steps[4][2]) {
  Bitboard attacks = 0;
  for (int i = 0; i < 4; ++i) {
    int file = file_of(sq) + steps[i][0], rank = rank_of(sq) + steps[i][1];
    while (file >= 0 && file < 8 && rank >= 0 && rank < 8) {
      attacks |= square_bb(rank * 8 + file);
      if (occupied & square_bb(rank * 8 + file)) break;
      file += steps[i][0];
      rank += steps[i][1];
    }
  }
  return attacks;
}

std::string check_sliders(Rng& rng) {
  for (int sq = 0; sq < 64; ++sq) {
    const Bitboard rook_mask = detail::ROOK_MAGIC[sq].mask, bishop_mask = detail::BISHOP_MAGIC[sq].mask;
    Bitboard subset = 0;
    do {  // every relevant rook occupancy
      if (rook_attacks(sq, subset) != walk(sq, subset, ROOK_STEPS)) return "rook table at " + std::to_string(sq);
      subset = (subset - rook_mask) & rook_mask;
    } while (subset);
    do {
      if (bishop_attacks(sq, subset) != walk(sq, subset, BISHOP_STEPS)) return "bishop table at " + std::to_string(sq);
      subset = (subset - bishop_mask) & bishop_mask;
    } while (subset);
    for (int i = 0; i < 2000; ++i) {  // arbitrary occupancies, including the masked-out edges
      const Bitboard occupied = rng.next() & rng.next();
      const bool rook_ok = rook_attacks(sq, occupied) == walk(sq, occupied, ROOK_STEPS);
      const bool bishop_ok = bishop_attacks(sq, occupied) == walk(sq, occupied, BISHOP_STEPS);
      if (!rook_ok || !bishop_ok) return "slider lookup at " + std::to_string(sq);
    }
  }
  return "";
}

bool same_position(const Position& a, const Position& b) {
  for (int t = 0; t < 7; ++t)
    if (a.by_type[t] != b.by_type[t]) return false;
  for (int sq = 0; sq < 64; ++sq)
    if (a.board[sq] != b.board[sq]) return false;
  return a.by_color[WHITE] == b.by_color[WHITE] && a.by_color[BLACK] == b.by_color[BLACK] && a.hash == b.hash &&
         a.turn == b.turn && a.castling == b.castling && a.ep == b.ep && a.halfmove == b.halfmove && a.ply == b.ply;
}

const char* check_layout(const Position& p) {
  if (p.hash != p.compute_hash()) return "incremental hash differs from recomputed hash";
  if (p.by_type[NO_PIECE_TYPE] != 0 || (p.by_color[WHITE] & p.by_color[BLACK])) return "bitboards overlap";
  Bitboard typed = 0;
  for (int t = PAWN; t <= KING; ++t) {
    if (typed & p.by_type[t]) return "piece-type bitboards overlap";
    typed |= p.by_type[t];
  }
  if (typed != p.occupied()) return "type and color bitboards disagree";
  for (int sq = 0; sq < 64; ++sq) {
    const std::uint8_t piece = p.board[sq];
    const bool present = (p.occupied() >> sq) & 1;
    if (present != (piece != 0)) return "mailbox and bitboards disagree";
    const Bitboard same_kind = p.by_type[piece_type(piece)] & p.by_color[piece_color(piece)];
    if (piece && !((same_kind >> sq) & 1)) return "mailbox piece differs";
  }
  return nullptr;
}

// A right needs the rook on its corner and the king at home -- or no king at
// all: python-chess keeps the rights of a king that was captured by a king.
const char* check_castling(const Position& p) {
  const struct {
    std::uint8_t right;
    Color color;
    int king, rook;
  } homes[4] = {
      {WHITE_OO, WHITE, 4, 7}, {WHITE_OOO, WHITE, 4, 0}, {BLACK_OO, BLACK, 60, 63}, {BLACK_OOO, BLACK, 60, 56}};
  for (const auto& h : homes) {
    if (!(p.castling & h.right)) continue;
    const bool king_ok = p.board[h.king] == make_piece(h.color, KING) || p.king_square(h.color) == NO_SQUARE;
    if (!king_ok || p.board[h.rook] != make_piece(h.color, ROOK)) return "castling right without king and rook at home";
  }
  return nullptr;
}

// visible_mask, has_moves and king_capturable are fast paths; rebuild each from the move list.
const char* check_moves(const Position& p) {
  Move moves[MAX_MOVES];
  for (const Color side : {WHITE, BLACK}) {
    const bool to_move = side == p.side_to_move();
    const int count = p.gen_moves_as(side, to_move, moves);
    if (count > MAX_MOVES) return "move list overflow";
    Bitboard visible = p.by_color[side];
    bool takes_king = false;
    for (int i = 0; i < count; ++i) {
      const Move m = moves[i];
      visible |= square_bb(m.to);
      const bool diagonal = (m.to - m.from) & 1;
      if (piece_type(p.board[m.from]) == PAWN && m.to == p.ep && diagonal && !p.board[m.to])
        visible |= square_bb(side == WHITE ? m.to - 8 : m.to + 8);  // referee: is_en_passant(move)
      takes_king |= piece_type(p.board[m.to]) == KING;
      Move parsed;
      if (!Move::parse(m.uci(), parsed) || parsed != m) return "uci round trip";
      if (to_move && !p.is_pseudo_legal(m)) return "generated move is not pseudo-legal";
    }
    if (visible != p.visible_mask(side)) return "visible_mask differs from the squares of the move list";
    if (to_move) {
      if (p.has_moves() != (count > 0)) return "has_moves differs from the move list";
      const bool capturable = p.king_square(~side) == NO_SQUARE || takes_king;
      if (p.king_capturable() != capturable) return "king_capturable differs from the move list";
    }
  }
  return nullptr;
}

std::string play_game(Rng& rng, const Position& start, bool stop_when_over) {
  Game game(start, MAX_GAME_PLIES);
  std::map<std::string, int> seen;  // the referee's Counter, keyed by the exact position key
  Move moves[MAX_MOVES];
  for (;;) {
    const Position& p = game.position();
    const char* problem = check_layout(p);
    if (problem == nullptr) problem = check_castling(p);
    if (problem == nullptr) problem = check_moves(p);
    if (problem == nullptr && ++seen[p.repetition_key_string()] != game.repetitions())
      problem = "Game::repetitions differs from counting exact keys";
    if (problem != nullptr) return std::string(problem) + " at " + p.repetition_key_string();
    const int count = p.gen_moves(moves);
    if (count == 0 || p.ply >= MAX_GAME_PLIES || (stop_when_over && game.outcome().over())) return "";
    const Position before = p;
    const Move move = moves[rng.below(std::uint64_t(count))];
    game.push(move);
    if (rng.below(8) == 0) {  // undo and redo now and then
      game.pop();
      if (!same_position(game.position(), before)) return "Game::pop did not restore the position";
      game.push(move);
    }
  }
}

}  // namespace

std::string run(int games) {
  Rng rng(0xC0FFEE1234ULL);
  std::string failure = check_sliders(rng);
  if (!failure.empty()) return failure;

  Position from_text;
  if (!Position::from_fen(SETUPS[0], from_text) || !same_position(from_text, Position::startpos()))
    return "from_fen(start position) differs from startpos()";
  const char* const rejected[] = {
      "",                            // no board
      "8/8/8/8/8/8/8 w - - 0 1",     // seven ranks
      "9/8/8/8/8/8/8/8 w - - 0 1",   // nine files
      "KK6/8/8/8/8/8/8/8 w - - 0 1", // two kings of one color
      "8/8/8/8/8/8/8/8 x - - 0 1",   // bad side to move
      "8/8/8/8/8/8/8/8 w X - 0 1",   // bad castling flag
      "8/8/8/8/8/8/8/8 w - e4 0 1",  // en-passant square off ranks 3 and 6
      "8/8/8/8/8/8/8/8 w - - -1 1",  // negative clock
  };
  for (const char* fen : rejected)
    if (Position::from_fen(fen, from_text)) return std::string("from_fen accepted ") + fen;

  const int setups = int(sizeof SETUPS / sizeof SETUPS[0]);
  for (int i = 0; i < games; ++i) {
    Position start;
    if (!Position::from_fen(SETUPS[i % setups], start)) return std::string("from_fen rejected ") + SETUPS[i % setups];
    failure = play_game(rng, start, i % 3 == 0);
    if (!failure.empty()) return failure;
  }
  return "";
}

}  // namespace selftest
}  // namespace fow
