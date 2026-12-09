// Two things the rules engine does not export: the set of pieces attacking a
// square (it only answers yes/no), and a generator for capturing moves only
// (the quiescence search would otherwise generate and discard every quiet move).
#ifndef FOW_SEARCH_ATTACKS_HPP
#define FOW_SEARCH_ATTACKS_HPP

#include "../engine/fow.hpp"

namespace fowsearch {

// Pieces of `by` that attack `sq` (a real square, 0..63).
inline fow::Bitboard attackers_of(const fow::Position& p, fow::Color by, int sq) {
  const fow::Bitboard occ = p.occupied();
  return ((fow::pawn_attacks(~by, sq) & p.by_type[fow::PAWN]) | (fow::knight_attacks(sq) & p.by_type[fow::KNIGHT]) |
          (fow::king_attacks(sq) & p.by_type[fow::KING]) |
          (fow::bishop_attacks(sq, occ) & (p.by_type[fow::BISHOP] | p.by_type[fow::QUEEN])) |
          (fow::rook_attacks(sq, occ) & (p.by_type[fow::ROOK] | p.by_type[fow::QUEEN]))) &
         p.by_color[by];
}

// Captures of the side to move (en passant included) and pawn moves to the last
// rank.  Promotions come as queen and knight only.  Every move returned is one
// of Position::gen_moves; returns the count.
int gen_captures(const fow::Position& p, fow::Move* out);

}  // namespace fowsearch

#endif  // FOW_SEARCH_ATTACKS_HPP
