#include "attacks.hpp"

namespace fowsearch {

namespace {

using fow::Bitboard;
using fow::Move;

Move* add_captures(Move* out, int from, Bitboard targets) {
  while (targets) *out++ = Move(from, fow::pop_lsb(targets));
  return out;
}

}  // namespace

int gen_captures(const fow::Position& p, Move* out) {
  Move* m = out;
  const fow::Color side = p.side_to_move();
  const Bitboard own = p.by_color[side], enemy = p.by_color[~side], occ = own | enemy;

  for (Bitboard b = p.by_type[fow::KNIGHT] & own; b;) {
    const int from = fow::pop_lsb(b);
    m = add_captures(m, from, fow::knight_attacks(from) & enemy);
  }
  for (Bitboard b = p.by_type[fow::BISHOP] & own; b;) {
    const int from = fow::pop_lsb(b);
    m = add_captures(m, from, fow::bishop_attacks(from, occ) & enemy);
  }
  for (Bitboard b = p.by_type[fow::ROOK] & own; b;) {
    const int from = fow::pop_lsb(b);
    m = add_captures(m, from, fow::rook_attacks(from, occ) & enemy);
  }
  for (Bitboard b = p.by_type[fow::QUEEN] & own; b;) {
    const int from = fow::pop_lsb(b);
    m = add_captures(m, from, (fow::bishop_attacks(from, occ) | fow::rook_attacks(from, occ)) & enemy);
  }
  for (Bitboard b = p.by_type[fow::KING] & own; b;) {
    const int from = fow::pop_lsb(b);
    m = add_captures(m, from, fow::king_attacks(from) & enemy);
  }

  const Bitboard pawns = p.by_type[fow::PAWN] & own;
  const Bitboard last = fow::RANK_1 | fow::RANK_8;
  for (Bitboard b = pawns; b;) {
    const int from = fow::pop_lsb(b);
    for (Bitboard targets = fow::pawn_attacks(side, from) & enemy; targets;) {
      const int to = fow::pop_lsb(targets);
      if (fow::square_bb(to) & last) {
        *m++ = Move(from, to, fow::QUEEN);
        *m++ = Move(from, to, fow::KNIGHT);
      } else {
        *m++ = Move(from, to);
      }
    }
  }
  const Bitboard pushed = (side == fow::WHITE ? pawns << 8 : pawns >> 8) & ~occ & last;
  for (Bitboard b = pushed; b;) {
    const int to = fow::pop_lsb(b);
    *m++ = Move(side == fow::WHITE ? to - 8 : to + 8, to, fow::QUEEN);
  }
  if (p.ep != fow::NO_SQUARE && !(occ & fow::square_bb(p.ep))) {
    const Bitboard rank = side == fow::WHITE ? fow::RANK_5 : fow::RANK_4;
    for (Bitboard b = pawns & fow::pawn_attacks(~side, p.ep) & rank; b;) *m++ = Move(fow::pop_lsb(b), p.ep);
  }
  return int(m - out);
}

}  // namespace fowsearch
