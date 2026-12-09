#include "features.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "attacks.hpp"

namespace fowsearch {

const char* const kFeatureNames[kFeatureCount] = {
#define X(name) #name,
    FOW_FEATURES(X)
#undef X
};

namespace {

using fow::Bitboard;
using fow::Color;
using fow::Position;

constexpr int kMaxListed = 16;

// What one side's pieces reach.
struct Reach {
  Bitboard by_type[7];  // squares attacked by its pieces of each type (pawns: their capture squares)
  Bitboard all;
  Bitboard visible;     // Position::visible_mask
  int mobility[7];      // squares attacked that hold no piece of its own, summed over the pieces of a type
  int zone_hits[7];     // pieces of each type attacking a square of the other king's zone
  // Its knights, bishops, rooks and queens one by one (the first kMaxListed of them).
  int listed;
  Bitboard attacks[kMaxListed];
  std::uint8_t type[kMaxListed], square[kMaxListed];
};

Bitboard pawn_span(Color side, Bitboard pawns) {
  return side == fow::WHITE ? ((pawns & ~fow::FILE_A) << 7) | ((pawns & ~fow::FILE_H) << 9)
                            : ((pawns & ~fow::FILE_A) >> 9) | ((pawns & ~fow::FILE_H) >> 7);
}

Bitboard attacks_from(int type, int sq, Bitboard occ) {
  switch (type) {
    case fow::KNIGHT: return fow::knight_attacks(sq);
    case fow::BISHOP: return fow::bishop_attacks(sq, occ);
    case fow::ROOK: return fow::rook_attacks(sq, occ);
    case fow::QUEEN: return fow::bishop_attacks(sq, occ) | fow::rook_attacks(sq, occ);
    default: return fow::king_attacks(sq);
  }
}

// `zone`: the other king's square and the squares next to it (0 without that king).
Reach reach_of(const Position& p, Color side, Bitboard zone) {
  Reach reach{};
  const Bitboard own = p.by_color[side], occ = p.occupied();
  const Bitboard pawns = p.pieces(side, fow::PAWN);
  reach.by_type[fow::PAWN] = pawn_span(side, pawns);
  // A pawn attacks a square exactly when a pawn of the other colour on that square attacks it.
  reach.zone_hits[fow::PAWN] = fow::popcount(pawns & pawn_span(~side, zone));
  Bitboard non_pawn = 0;  // squares attacked by anything but a pawn
  for (int type = fow::KNIGHT; type <= fow::KING; ++type) {
    for (Bitboard b = p.pieces(side, fow::PieceType(type)); b;) {
      const int sq = fow::pop_lsb(b);
      const Bitboard attacks = attacks_from(type, sq, occ);
      reach.by_type[type] |= attacks;
      reach.mobility[type] += fow::popcount(attacks & ~own);
      reach.zone_hits[type] += (attacks & zone) != 0;
      if (type != fow::KING && reach.listed < kMaxListed) {
        reach.attacks[reach.listed] = attacks;
        reach.type[reach.listed] = std::uint8_t(type);
        reach.square[reach.listed++] = std::uint8_t(sq);
      }
    }
    non_pawn |= reach.by_type[type];
  }
  reach.all = non_pawn | reach.by_type[fow::PAWN];
  // Position::visible_mask(side), from the attack sets already at hand.
  const bool white = side == fow::WHITE;
  const Bitboard single = (white ? pawns << 8 : pawns >> 8) & ~occ;
  const Bitboard twice = (white ? single << 8 : single >> 8) & ~occ &
                         (white ? fow::RANK_3 | fow::RANK_4 : fow::RANK_6 | fow::RANK_5);
  reach.visible = own | non_pawn | single | twice | (reach.by_type[fow::PAWN] & p.by_color[~side]);
  if (side == p.side_to_move() && p.ep != fow::NO_SQUARE && !(occ & fow::square_bb(p.ep)) &&
      (pawns & fow::pawn_attacks(~side, p.ep) & (white ? fow::RANK_5 : fow::RANK_4)))
    reach.visible |= fow::square_bb(p.ep) | fow::square_bb(white ? p.ep - 8 : p.ep + 8);
  return reach;
}

// Four counts from `first` on: unseen and seen squares of `rays`, each for an enemy `force` of 1+ and of 2+.
void lines(std::int16_t* first, Bitboard rays, Bitboard unseen, int force) {
  const std::int16_t hidden = std::int16_t(fow::popcount(rays & unseen));
  const std::int16_t shown = std::int16_t(fow::popcount(rays & ~unseen));
  first[0] = force >= 1 ? hidden : 0;
  first[1] = force >= 2 ? hidden : 0;
  first[2] = force >= 1 ? shown : 0;
  first[3] = force >= 2 ? shown : 0;
}

void king_features(const Position& p, Color side, const Reach& mine, const Reach& theirs, std::int16_t* f) {
  const int king = p.king_square(side);
  if (king == fow::NO_SQUARE) return;
  const Bitboard own = p.by_color[side], enemy = p.by_color[~side], occ = own | enemy;
  const Bitboard pawns = p.pieces(side, fow::PAWN);
  const Bitboard unseen = ~mine.visible;
  const Bitboard straight = fow::rook_attacks(king, occ) & ~own;
  const Bitboard rank = fow::RANK_1 << (8 * fow::rank_of(king));
  const int heavy = fow::popcount((p.by_type[fow::ROOK] | p.by_type[fow::QUEEN]) & enemy);
  const int slanted = fow::popcount((p.by_type[fow::BISHOP] | p.by_type[fow::QUEEN]) & enemy);
  lines(f + RANK_UNSEEN_1, straight & rank, unseen, heavy);
  lines(f + FILE_UNSEEN_1, straight & ~rank, unseen, heavy);
  lines(f + DIAG_UNSEEN_1, fow::bishop_attacks(king, occ) & ~own, unseen, slanted);
  if (p.by_type[fow::KNIGHT] & enemy)
    f[KNIGHT_UNSEEN] = std::int16_t(fow::popcount(fow::knight_attacks(king) & ~own & unseen));

  const Bitboard around = fow::king_attacks(king);
  const int ahead = fow::rank_of(king) + (side == fow::WHITE ? 1 : -1);
  if (ahead >= 0 && ahead <= 7) {
    const Bitboard front = around & (fow::RANK_1 << (8 * ahead));
    f[SHELTER_NEAR] = std::int16_t(fow::popcount(front & pawns));
    f[SHELTER_FAR] = std::int16_t(fow::popcount((side == fow::WHITE ? front << 8 : front >> 8) & pawns));
  }
  Bitboard guarded = 0;  // by anything but the king itself
  for (int type = fow::PAWN; type <= fow::QUEEN; ++type) {
    f[ZONE_PAWN + type - fow::PAWN] = std::int16_t(theirs.zone_hits[type]);
    guarded |= mine.by_type[type];
  }
  f[ZONE_UNDEFENDED] = std::int16_t(fow::popcount(around & theirs.all & ~guarded));
  if (theirs.all & fow::square_bb(king))
    f[(attackers_of(p, ~side, king) & mine.visible) ? IN_CHECK_SEEN : IN_CHECK_UNSEEN] = 1;

  // The checks the enemy could give with its next move, by whether the checking piece would land
  // where this side sees it; and the pieces already bearing on the king from where it does not.
  const Bitboard by_rook = fow::rook_attacks(king, occ), by_bishop = fow::bishop_attacks(king, occ);
  const Bitboard by_knight = fow::knight_attacks(king), zone = around | fow::square_bb(king);
  for (int i = 0; i < theirs.listed; ++i) {
    const int type = theirs.type[i];
    const Bitboard from = type == fow::KNIGHT ? by_knight
                          : type == fow::BISHOP ? by_bishop : type == fow::ROOK ? by_rook : by_rook | by_bishop;
    const Bitboard landing = theirs.attacks[i] & from & ~enemy;
    f[UNSEEN_CHECK_KNIGHT + type - fow::KNIGHT] += std::int16_t(fow::popcount(landing & unseen));
    f[SEEN_CHECKS] += std::int16_t(fow::popcount(landing & ~unseen));
    if ((theirs.attacks[i] & zone) && (unseen & fow::square_bb(theirs.square[i]))) ++f[ZONE_UNSEEN];
  }
}

void pawn_features(Color side, Bitboard pawns, Bitboard enemy_pawns, std::int16_t* f) {
  for (Bitboard b = pawns; b;) {
    const int sq = fow::pop_lsb(b), rank = fow::rank_of(sq);
    const int advance = side == fow::WHITE ? rank : 7 - rank;  // 1 on the pawn's starting rank
    const Bitboard file = fow::FILE_A << fow::file_of(sq);
    const Bitboard beside = ((file & ~fow::FILE_A) >> 1) | ((file & ~fow::FILE_H) << 1);
    const Bitboard ahead = side == fow::WHITE ? (rank >= 7 ? 0 : ~Bitboard(0) << (8 * (rank + 1)))
                                              : (Bitboard(1) << (8 * rank)) - 1;
    if (advance >= 1 && advance <= 6 && !(enemy_pawns & (file | beside) & ahead)) ++f[PASSED_2 + advance - 1];
    if (pawns & file & ahead) ++f[DOUBLED];
    if (!(pawns & beside)) ++f[ISOLATED];
  }
}

void side_features(const Position& p, Color side, const Reach& mine, const Reach& theirs, std::int16_t* f) {
  const Bitboard own = p.by_color[side], enemy = p.by_color[~side];
  const Bitboard pawns = p.pieces(side, fow::PAWN);
  king_features(p, side, mine, theirs, f);
  f[CASTLING] = std::int16_t(fow::popcount(Bitboard((p.castling >> (2 * side)) & 3)));
  for (int type = fow::KNIGHT; type <= fow::QUEEN; ++type)
    f[MOBILITY_KNIGHT + type - fow::KNIGHT] = std::int16_t(mine.mobility[type]);
  f[VISION] = std::int16_t(fow::popcount(mine.visible & ~own));
  f[ENEMY_SEEN] = std::int16_t(fow::popcount(mine.visible & enemy));

  const Bitboard loose = theirs.all & ~mine.all;
  for (int type = fow::PAWN; type <= fow::QUEEN; ++type)
    f[HANGING_PAWN + type - fow::PAWN] = std::int16_t(fow::popcount(p.pieces(side, fow::PieceType(type)) & loose));
  const Bitboard by_minor = theirs.by_type[fow::PAWN] | theirs.by_type[fow::KNIGHT] | theirs.by_type[fow::BISHOP];
  f[MINOR_BY_PAWN] = std::int16_t(
      fow::popcount((p.pieces(side, fow::KNIGHT) | p.pieces(side, fow::BISHOP)) & theirs.by_type[fow::PAWN]));
  f[ROOK_BY_LESSER] = std::int16_t(fow::popcount(p.pieces(side, fow::ROOK) & by_minor));
  f[QUEEN_BY_LESSER] = std::int16_t(fow::popcount(p.pieces(side, fow::QUEEN) & (by_minor | theirs.by_type[fow::ROOK])));

  // Pieces nothing guards: in the fog the attacker is the one that is not seen, so a piece is safe
  // only if taking it costs something.
  const Bitboard unguarded = own & ~mine.all & ~pawns & ~p.by_type[fow::KING];
  f[LOOSE_MINOR] = std::int16_t(fow::popcount(unguarded & (p.by_type[fow::KNIGHT] | p.by_type[fow::BISHOP])));
  f[LOOSE_ROOK] = std::int16_t(fow::popcount(unguarded & p.by_type[fow::ROOK]));
  f[LOOSE_QUEEN] = std::int16_t(fow::popcount(unguarded & p.by_type[fow::QUEEN]));
  f[LOOSE_FAR] = std::int16_t(fow::popcount(
      unguarded & (side == fow::WHITE ? ~Bitboard(0) << 32 : (Bitboard(1) << 32) - 1)));

  // Pieces under attack from nothing this side sees: it does not know they need moving.
  for (Bitboard b = own & theirs.all & ~pawns & ~p.by_type[fow::KING]; b;) {
    const int sq = fow::pop_lsb(b);
    if (attackers_of(p, ~side, sq) & mine.visible) continue;
    const int type = fow::piece_type(p.board[sq]);
    ++f[type == fow::QUEEN ? STALKED_QUEEN : type == fow::ROOK ? STALKED_ROOK : STALKED_MINOR];
  }

  pawn_features(side, pawns, p.pieces(~side, fow::PAWN), f);
  f[BISHOP_PAIR] = fow::popcount(p.pieces(side, fow::BISHOP)) >= 2;
  for (Bitboard b = p.pieces(side, fow::ROOK); b;) {
    const Bitboard file = fow::FILE_A << fow::file_of(fow::pop_lsb(b));
    if (!(p.by_type[fow::PAWN] & file)) {
      ++f[ROOK_OPEN];
    } else if (!(pawns & file)) {
      ++f[ROOK_HALF_OPEN];
    }
  }
}

Bitboard zone_of(const Position& p, Color side) {
  const int king = p.king_square(side);
  return king == fow::NO_SQUARE ? 0 : fow::king_attacks(king) | fow::square_bb(king);
}

}  // namespace

void extract(const Position& p, Features& out) {
  std::memset(out.side, 0, sizeof out.side);
  const Color me = p.side_to_move(), other = ~me;
  const Reach mine = reach_of(p, me, zone_of(p, other)), theirs = reach_of(p, other, zone_of(p, me));
  side_features(p, me, mine, theirs, out.side[0]);
  side_features(p, other, theirs, mine, out.side[1]);
  out.phase = std::min(kFullPhase, 4 * fow::popcount(p.by_type[fow::QUEEN]) + 2 * fow::popcount(p.by_type[fow::ROOK]) +
                                       fow::popcount(p.by_type[fow::BISHOP] | p.by_type[fow::KNIGHT]));
}

int game_features(const char* ucis, std::uint8_t* boards, std::int16_t* features, std::int32_t* phases, int capacity) {
  Position p = Position::startpos();
  int rows = 0;
  for (const char* cursor = ucis;;) {
    while (*cursor == ' ') ++cursor;
    if (*cursor == '\0' || rows == capacity) return rows;
    const char* end = cursor;
    while (*end != '\0' && *end != ' ') ++end;
    fow::Move move;
    if (!fow::Move::parse(cursor, std::size_t(end - cursor), move) || !p.is_pseudo_legal(move)) return -1;
    Features row;
    extract(p, row);
    const Color me = p.side_to_move();
    const int flip = me == fow::WHITE ? 0 : 56;
    for (int sq = 0; sq < 64; ++sq) {
      const std::uint8_t piece = p.board[sq ^ flip];
      boards[64 * rows + sq] =
          piece == 0 ? 0 : std::uint8_t(fow::piece_type(piece) + (fow::piece_color(piece) == me ? 0 : 6));
    }
    std::int16_t* out = features + std::size_t(2) * kFeatureCount * rows;
    std::memcpy(out, row.side[0], kFeatureCount * sizeof(std::int16_t));
    std::memcpy(out + kFeatureCount, row.side[1], kFeatureCount * sizeof(std::int16_t));
    phases[rows] = row.phase;
    ++rows;
    p.make(move);
    cursor = end;
  }
}

}  // namespace fowsearch
