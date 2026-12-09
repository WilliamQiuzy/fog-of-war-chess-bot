// One observation string, parsed once so that "does this position look like
// what I was shown?" is a handful of bitboard comparisons instead of building
// and comparing 64 characters per candidate.
#ifndef FOW_SEARCH_VIEW_HPP
#define FOW_SEARCH_VIEW_HPP

#include <cstring>

#include "../engine/fow.hpp"

namespace fowsearch {

struct View {
  char text[65];
  fow::Bitboard visible;      // squares that are not '?'
  fow::Bitboard by_type[7];   // visible squares holding a piece of that type
  fow::Bitboard by_color[2];  // visible squares holding a piece of that colour
  std::uint8_t board[64];     // engine piece code; 0 for empty and for unseen squares

  // Accepts exactly 64 characters from "?-PNBRQKpnbrqk" followed by NUL.
  static bool parse(const char* text, View& out) {
    static const char kPieces[] = "-PNBRQK??pnbrqk";
    if (text == nullptr || std::strlen(text) != 64) return false;
    View v;
    std::memset(&v, 0, sizeof v);
    for (int sq = 0; sq < 64; ++sq) {
      const char ch = text[sq];
      v.text[sq] = ch;
      if (ch == '?') continue;
      const char* found = std::strchr(kPieces, ch);
      if (found == nullptr) return false;
      v.visible |= fow::square_bb(sq);
      const auto piece = std::uint8_t(found - kPieces);
      if (piece == 0) continue;
      v.board[sq] = piece;
      v.by_type[fow::piece_type(piece)] |= fow::square_bb(sq);
      v.by_color[fow::piece_color(piece)] |= fow::square_bb(sq);
    }
    out = v;
    return true;
  }

  // Position::observation(me) == text, for any view the referee can produce
  // (it always shows every piece of `me`).
  bool matches(const fow::Position& p, fow::Color me) const {
    if (p.by_color[me] != by_color[me]) return false;
    if ((p.by_color[~me] & visible) != by_color[~me]) return false;
    for (int t = fow::PAWN; t <= fow::KING; ++t)
      if ((p.by_type[t] & visible) != by_type[t]) return false;
    return p.visible_mask(me) == visible;
  }
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_VIEW_HPP
