#include "fow.hpp"

#include <cstdlib>
#include <cstring>

namespace fow {

namespace detail {
Magic ROOK_MAGIC[64];
Magic BISHOP_MAGIC[64];
Bitboard KNIGHT_ATTACKS[64];
Bitboard KING_ATTACKS[64];
Bitboard PAWN_ATTACKS[2][64];
}  // namespace detail

namespace {

constexpr int E1 = 4, E8 = 60, A1 = 0, H1 = 7, A8 = 56, H8 = 63;
constexpr std::size_t ROOK_TABLE_SIZE = 102400;
constexpr std::size_t BISHOP_TABLE_SIZE = 5248;
constexpr std::uint64_t ZOBRIST_SEED = 0x0F0E0D0C0B0A0908ULL;
constexpr char PIECE_CHARS[] = "-PNBRQK??pnbrqk?";
constexpr char CASTLING_FLAGS[] = "KQkq";
constexpr char PROMOTION_CHARS[] = "nbrq";
constexpr char START_BOARD[] = "RNBQKBNRPPPPPPPP--------------------------------pppppppprnbqkbnr";
constexpr int MAX_FEN_HALFMOVE = 1000000;
constexpr std::uint8_t ALL_RIGHTS = WHITE_OO | WHITE_OOO | BLACK_OO | BLACK_OOO;
constexpr std::uint8_t SIDE_RIGHTS[2] = {WHITE_OO | WHITE_OOO, BLACK_OO | BLACK_OOO};

struct CastlingHome {
  std::uint8_t right;
  Color color;
  int king;
  int rook;
};
constexpr CastlingHome CASTLING_HOMES[4] = {
    {WHITE_OO, WHITE, E1, H1}, {WHITE_OOO, WHITE, E1, A1}, {BLACK_OO, BLACK, E8, H8}, {BLACK_OOO, BLACK, E8, A8}};

// Multipliers found offline by random search; init() rebuilds the tables from
// them and `fow_cli selftest` checks every table entry against ray walking.
constexpr Bitboard ROOK_FACTORS[64] = {
    0x0080021620804001ULL, 0x0040001000200041ULL, 0x0200102200088040ULL, 0x4080040800821000ULL,
    0x2200020004200810ULL, 0x4B00020C000D0008ULL, 0x01000C4183000600ULL, 0x2080010000402C80ULL,
    0x8002800826864000ULL, 0x0410802000884000ULL, 0x0C01004010200100ULL, 0x020300100100203CULL,
    0x0450800801040080ULL, 0x4010800200040080ULL, 0x8804000208048110ULL, 0x0C40800080004100ULL,
    0xA2018880024004A0ULL, 0x0080848020004004ULL, 0x1010410010200101ULL, 0x2010008008008010ULL,
    0x0A08010004110008ULL, 0x0802080104209040ULL, 0x0080040090010802ULL, 0x0280020000841069ULL,
    0x080C400080248000ULL, 0x2048850100224008ULL, 0x00200800C0300040ULL, 0x11400D0100201000ULL,
    0x0041001100080204ULL, 0x4802000200040810ULL, 0x0100080C00103601ULL, 0x0020084200043085ULL,
    0x0100804000800022ULL, 0x0460401000402002ULL, 0x8309002001001044ULL, 0x0000800800801000ULL,
    0x0000800800800400ULL, 0xB542040080800200ULL, 0x1041000401000200ULL, 0x000318B04A000401ULL,
    0x0280082000484000ULL, 0x0080400081010030ULL, 0x0010002000108080ULL, 0x012010002101000AULL,
    0x0801000408010012ULL, 0x0004008002008004ULL, 0x0AD1005200110014ULL, 0x4000004110820004ULL,
    0x9400400080003080ULL, 0x0000802200490200ULL, 0x1521100080200280ULL, 0x9021000824100100ULL,
    0x0081080080840280ULL, 0x0002000904100200ULL, 0x0130024801302400ULL, 0x0102008100442200ULL,
    0x0080984063800101ULL, 0x0016810201412812ULL, 0x40200101603008C1ULL, 0x2851100004082101ULL,
    0x1049001002880005ULL, 0x0081000804000201ULL, 0x100020901208410CULL, 0x0101064400813102ULL,
};
constexpr Bitboard BISHOP_FACTORS[64] = {
    0x24E0440C00802202ULL, 0x00881808841A4500ULL, 0x29C1021085004190ULL, 0x18C4041080042020ULL,
    0x0841104000008108ULL, 0x890828080880C088ULL, 0x0006021024062018ULL, 0x2000404044104040ULL,
    0x09000504104A0210ULL, 0x0088390204040820ULL, 0x4001420082008402ULL, 0x028108048B001142ULL,
    0x1C00140421001008ULL, 0x0008021212200400ULL, 0x080000581A082004ULL, 0x3000048208027204ULL,
    0x0120004044148482ULL, 0x4021000808108090ULL, 0x0084011808009452ULL, 0x11C802242020E000ULL,
    0x0124002210140002ULL, 0x4009008200420200ULL, 0x0000830202100202ULL, 0x9002042500420200ULL,
    0x0A60200004480210ULL, 0x0402481020480080ULL, 0x8001100101004200ULL, 0x6240104004004080ULL,
    0x1124848014002000ULL, 0x00180200204100A0ULL, 0x8020890844880800ULL, 0x0000802009040204ULL,
    0x0410042041100280ULL, 0x0804022000020440ULL, 0x2418280400480024ULL, 0x0801080800420A00ULL,
    0x4002248400020020ULL, 0x3020004102038084ULL, 0x84280110601C0200ULL, 0x2004004208088080ULL,
    0x0008022220041210ULL, 0x00820E0120000440ULL, 0x0002002201020822ULL, 0x0000002019000804ULL,
    0x0211204C10101100ULL, 0x0604808081001200ULL, 0x1010029204030041ULL, 0x1008090102110621ULL,
    0x0002015002100C00ULL, 0x06002C040404400AULL, 0xC030002201100011ULL, 0x4040008020884000ULL,
    0x0248000903040100ULL, 0xC010092008008040ULL, 0x6008084108020494ULL, 0x28102182008E0042ULL,
    0x0010210820842002ULL, 0x4080020111491002ULL, 0x0108100084008800ULL, 0x0022242100420221ULL,
    0x10A8008110020210ULL, 0x400019122A900102ULL, 0x00800A1051080300ULL, 0x0420222088008080ULL,
};

constexpr int ROOK_STEPS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
constexpr int BISHOP_STEPS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
constexpr int KNIGHT_STEPS[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
constexpr int KING_STEPS[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};

Bitboard g_rook_table[ROOK_TABLE_SIZE];
Bitboard g_bishop_table[BISHOP_TABLE_SIZE];
std::uint64_t g_zobrist_piece[16][64];
std::uint64_t g_zobrist_castling[16];
std::uint64_t g_zobrist_ep[64];
std::uint64_t g_zobrist_turn;
std::uint8_t g_corner_keep[64];  // rights surviving a move from or to the square (rook corners)

bool on_board(int file, int rank) { return file >= 0 && file < 8 && rank >= 0 && rank < 8; }

Bitboard step_attacks(int sq, const int steps[][2], int count) {
  Bitboard attacks = 0;
  for (int i = 0; i < count; ++i) {
    const int file = file_of(sq) + steps[i][0], rank = rank_of(sq) + steps[i][1];
    if (on_board(file, rank)) attacks |= square_bb(rank * 8 + file);
  }
  return attacks;
}

Bitboard ray_attacks(int sq, Bitboard occupied, const int steps[4][2]) {
  Bitboard attacks = 0;
  for (int i = 0; i < 4; ++i) {
    int file = file_of(sq) + steps[i][0], rank = rank_of(sq) + steps[i][1];
    while (on_board(file, rank)) {
      const Bitboard bit = square_bb(rank * 8 + file);
      attacks |= bit;
      if (occupied & bit) break;
      file += steps[i][0];
      rank += steps[i][1];
    }
  }
  return attacks;
}

void init_magics(detail::Magic* magics, Bitboard* table, const Bitboard* factors, const int steps[4][2]) {
  std::size_t offset = 0;
  for (int sq = 0; sq < 64; ++sq) {
    const Bitboard edges = ((RANK_1 | RANK_8) & ~(RANK_1 << (8 * rank_of(sq)))) |
                           ((FILE_A | FILE_H) & ~(FILE_A << file_of(sq)));
    detail::Magic& m = magics[sq];
    m.mask = ray_attacks(sq, 0, steps) & ~edges;
    m.factor = factors[sq];
    m.shift = unsigned(64 - popcount(m.mask));
    m.table = table + offset;
    Bitboard subset = 0;
    do {  // carry-rippler walk over every subset of the mask
      table[offset + ((subset * m.factor) >> m.shift)] = ray_attacks(sq, subset, steps);
      subset = (subset - m.mask) & m.mask;
    } while (subset);
    offset += std::size_t(1) << popcount(m.mask);
  }
}

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

bool build_tables() {
  for (int sq = 0; sq < 64; ++sq) {
    detail::KNIGHT_ATTACKS[sq] = step_attacks(sq, KNIGHT_STEPS, 8);
    detail::KING_ATTACKS[sq] = step_attacks(sq, KING_STEPS, 8);
    const int up[2][2] = {{-1, 1}, {1, 1}}, down[2][2] = {{-1, -1}, {1, -1}};
    detail::PAWN_ATTACKS[WHITE][sq] = step_attacks(sq, up, 2);
    detail::PAWN_ATTACKS[BLACK][sq] = step_attacks(sq, down, 2);
    g_corner_keep[sq] = ALL_RIGHTS;
  }
  g_corner_keep[A1] = std::uint8_t(ALL_RIGHTS & ~WHITE_OOO);
  g_corner_keep[H1] = std::uint8_t(ALL_RIGHTS & ~WHITE_OO);
  g_corner_keep[A8] = std::uint8_t(ALL_RIGHTS & ~BLACK_OOO);
  g_corner_keep[H8] = std::uint8_t(ALL_RIGHTS & ~BLACK_OO);
  init_magics(detail::ROOK_MAGIC, g_rook_table, ROOK_FACTORS, ROOK_STEPS);
  init_magics(detail::BISHOP_MAGIC, g_bishop_table, BISHOP_FACTORS, BISHOP_STEPS);

  std::uint64_t state = ZOBRIST_SEED;
  for (auto& per_piece : g_zobrist_piece)
    for (auto& key : per_piece) key = splitmix64(state);
  for (auto& key : g_zobrist_castling) key = splitmix64(state);
  for (auto& key : g_zobrist_ep) key = splitmix64(state);
  g_zobrist_turn = splitmix64(state);
  return true;
}

[[maybe_unused]] const bool g_initialized_before_main = (init(), true);

Position empty_position() {
  Position p;
  std::memset(&p, 0, sizeof p);
  p.ep = NO_SQUARE;
  p.hash = g_zobrist_castling[0];
  return p;
}

void set_castling(Position& p, std::uint8_t rights) {
  p.hash ^= g_zobrist_castling[p.castling] ^ g_zobrist_castling[rights];
  p.castling = rights;
}

Move* add_targets(Move* out, int from, Bitboard targets) {
  while (targets) *out++ = Move(from, pop_lsb(targets));
  return out;
}

// python-chess promotes on any move to rank 1 or 8, whatever the pawn's color.
Move* add_pawn_move(Move* out, int from, int to) {
  if (square_bb(to) & (RANK_1 | RANK_8)) {
    for (int promo = QUEEN; promo >= KNIGHT; --promo) *out++ = Move(from, to, promo);
  } else {
    *out++ = Move(from, to);
  }
  return out;
}

struct PawnPushes {
  Bitboard single;
  Bitboard twice;
};

// Same expressions as chess.Board.generate_pseudo_legal_moves, including the
// (never reachable) double step of a pawn standing on its own back rank.
PawnPushes pawn_pushes(Color side, Bitboard pawns, Bitboard occupied) {
  if (side == WHITE) {
    const Bitboard single = (pawns << 8) & ~occupied;
    return {single, (single << 8) & ~occupied & (RANK_3 | RANK_4)};
  }
  const Bitboard single = (pawns >> 8) & ~occupied;
  return {single, (single >> 8) & ~occupied & (RANK_6 | RANK_5)};
}

Bitboard pawn_attack_span(Color side, Bitboard pawns) {
  return side == WHITE ? ((pawns & ~FILE_A) << 7) | ((pawns & ~FILE_H) << 9)
                       : ((pawns & ~FILE_A) >> 9) | ((pawns & ~FILE_H) >> 7);
}

// Pawns of `side` that python-chess lets capture on the en-passant square.
Bitboard ep_capturers(const Position& p, Color side) {
  if (p.ep == NO_SQUARE || (p.occupied() & square_bb(p.ep))) return 0;
  return p.pieces(side, PAWN) & pawn_attacks(~side, p.ep) & (side == WHITE ? RANK_5 : RANK_4);
}

bool parse_fen_board(const std::string& text, Position& p) {
  int file = 0, rank = 7;
  for (const char ch : text) {
    if (ch == '/') {
      if (file != 8 || rank == 0) return false;
      file = 0;
      --rank;
    } else if (ch >= '1' && ch <= '8') {
      file += ch - '0';
      if (file > 8) return false;
    } else {
      const char* found = std::strchr(PIECE_CHARS + 1, ch);
      if (found == nullptr || ch == '?' || ch == '\0' || file >= 8) return false;
      const auto piece = std::uint8_t(found - PIECE_CHARS);
      p.put_piece(rank * 8 + file, piece_color(piece), piece_type(piece));
      ++file;
    }
  }
  return rank == 0 && file == 8 && popcount(p.pieces(WHITE, KING)) <= 1 && popcount(p.pieces(BLACK, KING)) <= 1;
}

bool parse_fen_castling(const std::string& text, Position& p) {
  if (text == "-") return true;
  std::uint8_t rights = 0;
  for (const char ch : text) {
    const char* found = std::strchr(CASTLING_FLAGS, ch);
    if (found == nullptr || ch == '\0') return false;
    rights |= std::uint8_t(1 << (found - CASTLING_FLAGS));
  }
  // chess.Board.clean_castling_rights: king on e1/e8 and rook on its corner.
  for (const CastlingHome& home : CASTLING_HOMES) {
    const bool king_home = p.board[home.king] == make_piece(home.color, KING);
    const bool rook_home = p.board[home.rook] == make_piece(home.color, ROOK);
    if (!king_home || !rook_home) rights &= std::uint8_t(~home.right);
  }
  set_castling(p, rights);
  return true;
}

bool parse_fen_number(const std::string& text, std::int32_t& out) {
  if (text.empty() || text.size() > 7) return false;
  std::int32_t value = 0;
  for (const char ch : text) {
    if (ch < '0' || ch > '9') return false;
    value = value * 10 + (ch - '0');
  }
  out = value;
  return value <= MAX_FEN_HALFMOVE;
}

std::vector<std::string> split_fields(const std::string& text) {
  std::vector<std::string> fields;
  std::size_t pos = 0;
  while (pos < text.size()) {
    while (pos < text.size() && text[pos] == ' ') ++pos;
    std::size_t end = pos;
    while (end < text.size() && text[end] != ' ') ++end;
    if (end > pos) fields.push_back(text.substr(pos, end - pos));
    pos = end;
  }
  return fields;
}

}  // namespace

void init() {
  static const bool built = build_tables();
  (void)built;
}

char piece_char(std::uint8_t piece) { return PIECE_CHARS[piece & 15]; }

// --------------------------------------------------------------------------- Move

int Move::to_uci(char out[6]) const {
  out[0] = char('a' + file_of(from));
  out[1] = char('1' + rank_of(from));
  out[2] = char('a' + file_of(to));
  out[3] = char('1' + rank_of(to));
  int length = 4;
  if (promo) out[length++] = " pnbrqk"[promo];
  out[length] = '\0';
  return length;
}

std::string Move::uci() const {
  char text[6];
  return std::string(text, std::size_t(to_uci(text)));
}

bool Move::parse(const char* text, std::size_t length, Move& out) {
  if (length != 4 && length != 5) return false;
  for (int i = 0; i < 4; i += 2) {
    if (text[i] < 'a' || text[i] > 'h' || text[i + 1] < '1' || text[i + 1] > '8') return false;
  }
  int promo = 0;
  if (length == 5) {
    const char* found = std::strchr(PROMOTION_CHARS, text[4]);
    if (found == nullptr || text[4] == '\0') return false;
    promo = KNIGHT + int(found - PROMOTION_CHARS);
  }
  const Move move((text[1] - '1') * 8 + (text[0] - 'a'), (text[3] - '1') * 8 + (text[2] - 'a'), promo);
  if (move.is_null()) return false;
  out = move;
  return true;
}

// --------------------------------------------------------------------------- Position

void Position::put_piece(int sq, Color c, PieceType t) {
  const std::uint8_t piece = make_piece(c, t);
  board[sq] = piece;
  by_type[t] |= square_bb(sq);
  by_color[c] |= square_bb(sq);
  hash ^= g_zobrist_piece[piece][sq];
}

void Position::remove_piece(int sq) {
  const std::uint8_t piece = board[sq];
  board[sq] = 0;
  by_type[piece_type(piece)] &= ~square_bb(sq);
  by_color[piece_color(piece)] &= ~square_bb(sq);
  hash ^= g_zobrist_piece[piece][sq];
}

Position Position::startpos() {
  init();
  Position p = empty_position();
  for (int sq = 0; sq < 64; ++sq) {
    const char* found = std::strchr(PIECE_CHARS, START_BOARD[sq]);
    const auto piece = std::uint8_t(found - PIECE_CHARS);
    if (piece) p.put_piece(sq, piece_color(piece), piece_type(piece));
  }
  set_castling(p, ALL_RIGHTS);
  return p;
}

bool Position::from_fen(const std::string& fen, Position& out) {
  init();
  const std::vector<std::string> fields = split_fields(fen);
  if (fields.empty() || fields.size() > 6) return false;
  Position p = empty_position();
  if (!parse_fen_board(fields[0], p)) return false;
  if (fields.size() > 1) {
    if (fields[1] != "w" && fields[1] != "b") return false;
    if (fields[1] == "b") {
      p.turn = BLACK;
      p.hash ^= g_zobrist_turn;
    }
  }
  if (fields.size() > 2 && !parse_fen_castling(fields[2], p)) return false;
  if (fields.size() > 3 && fields[3] != "-") {
    const std::string& square = fields[3];
    if (square.size() != 2 || square[0] < 'a' || square[0] > 'h') return false;
    if (square[1] != '3' && square[1] != '6') return false;
    p.ep = std::uint8_t((square[1] - '1') * 8 + (square[0] - 'a'));
  }
  if (fields.size() > 4 && !parse_fen_number(fields[4], p.halfmove)) return false;
  std::int32_t move_number = 0;
  if (fields.size() > 5 && !parse_fen_number(fields[5], move_number)) return false;
  out = p;
  return true;
}

int Position::king_square(Color c) const {
  const Bitboard king = pieces(c, KING);
  return king ? lsb(king) : NO_SQUARE;
}

int Position::gen_moves_as(Color side, bool keep_ep, Move* out) const {
  Move* m = out;
  const Bitboard own = by_color[side], enemy = by_color[~side], occ = own | enemy;

  for (Bitboard b = by_type[KNIGHT] & own; b;) {
    const int from = pop_lsb(b);
    m = add_targets(m, from, knight_attacks(from) & ~own);
  }
  for (Bitboard b = by_type[BISHOP] & own; b;) {
    const int from = pop_lsb(b);
    m = add_targets(m, from, bishop_attacks(from, occ) & ~own);
  }
  for (Bitboard b = by_type[ROOK] & own; b;) {
    const int from = pop_lsb(b);
    m = add_targets(m, from, rook_attacks(from, occ) & ~own);
  }
  for (Bitboard b = by_type[QUEEN] & own; b;) {
    const int from = pop_lsb(b);
    m = add_targets(m, from, (bishop_attacks(from, occ) | rook_attacks(from, occ)) & ~own);
  }
  for (Bitboard b = by_type[KING] & own; b;) {
    const int from = pop_lsb(b);
    m = add_targets(m, from, king_attacks(from) & ~own);
  }

  // referee.FowBoard.generate_castling_moves: right, pieces at home, empty path.
  const int home = side == WHITE ? A1 : A8;
  if (board[home + 4] == make_piece(side, KING)) {
    const std::uint8_t rook = make_piece(side, ROOK);
    const std::uint8_t short_right = side == WHITE ? WHITE_OO : BLACK_OO;
    const std::uint8_t long_right = side == WHITE ? WHITE_OOO : BLACK_OOO;
    const Bitboard short_path = Bitboard(0x60) << home, long_path = Bitboard(0x0E) << home;
    if ((castling & short_right) && board[home + 7] == rook && !(occ & short_path)) *m++ = Move(home + 4, home + 6);
    if ((castling & long_right) && board[home] == rook && !(occ & long_path)) *m++ = Move(home + 4, home + 2);
  }

  const Bitboard pawns = by_type[PAWN] & own;
  if (!pawns) return int(m - out);
  for (Bitboard b = pawns; b;) {
    const int from = pop_lsb(b);
    for (Bitboard targets = pawn_attacks(side, from) & enemy; targets;) m = add_pawn_move(m, from, pop_lsb(targets));
  }
  const PawnPushes pushes = pawn_pushes(side, pawns, occ);
  const int up = side == WHITE ? 8 : -8;
  for (Bitboard b = pushes.single; b;) {
    const int to = pop_lsb(b);
    m = add_pawn_move(m, to - up, to);
  }
  for (Bitboard b = pushes.twice; b;) {
    const int to = pop_lsb(b);
    *m++ = Move(to - 2 * up, to);
  }
  if (keep_ep) {
    for (Bitboard b = ep_capturers(*this, side); b;) *m++ = Move(pop_lsb(b), ep);
  }
  return int(m - out);
}

bool Position::has_moves() const {
  const Color side = Color(turn);
  const Bitboard own = by_color[side], enemy = by_color[~side], occ = own | enemy;
  for (Bitboard b = by_type[KING] & own; b;)
    if (king_attacks(pop_lsb(b)) & ~own) return true;
  for (Bitboard b = by_type[KNIGHT] & own; b;)
    if (knight_attacks(pop_lsb(b)) & ~own) return true;
  const Bitboard pawns = by_type[PAWN] & own;
  // A double step needs the single step, and castling needs a free square next to the king.
  if (pawn_pushes(side, pawns, occ).single || (pawn_attack_span(side, pawns) & enemy)) return true;
  if (ep_capturers(*this, side)) return true;
  for (Bitboard b = (by_type[BISHOP] | by_type[QUEEN]) & own; b;)
    if (bishop_attacks(pop_lsb(b), occ) & ~own) return true;
  for (Bitboard b = (by_type[ROOK] | by_type[QUEEN]) & own; b;)
    if (rook_attacks(pop_lsb(b), occ) & ~own) return true;
  return false;
}

bool Position::is_pseudo_legal(Move m) const {
  Move moves[MAX_MOVES];
  const int count = gen_moves(moves);
  for (int i = 0; i < count; ++i)
    if (moves[i] == m) return true;
  return false;
}

void Position::make(Move m) {
  const Color us = Color(turn);
  const int from = m.from, to = m.to;
  const PieceType moving = piece_type(board[from]);
  const int previous_ep = ep;
  ep = NO_SQUARE;
  ++halfmove;
  ++ply;

  if (moving == KING && (to - from == 2 || from - to == 2)) {
    // python-chess plays this as "king takes own rook": never a zeroing move.
    const int home = from & 56;
    const int rook_from = to > from ? home + 7 : home, rook_to = to > from ? home + 5 : home + 3;
    remove_piece(from);
    remove_piece(rook_from);
    put_piece(to, us, KING);
    put_piece(rook_to, us, ROOK);
    set_castling(*this, castling & std::uint8_t(~SIDE_RIGHTS[us]));
  } else {
    const std::uint8_t captured = board[to];
    if (moving == PAWN || captured) halfmove = 0;
    // chess.Board.push: an if/elif, so a king that captures the enemy king on
    // its home square leaves the dead king's rights in place.
    std::uint8_t rights = castling & g_corner_keep[from] & g_corner_keep[to];
    if (moving == KING) {
      rights &= std::uint8_t(~SIDE_RIGHTS[us]);
    } else if (piece_type(captured) == KING && rank_of(to) == (us == WHITE ? 7 : 0)) {
      rights &= std::uint8_t(~SIDE_RIGHTS[~us]);
    }
    set_castling(*this, rights);
    if (captured) remove_piece(to);
    remove_piece(from);
    if (moving == PAWN) {
      const int diff = to - from;
      if (diff == 16 && rank_of(from) == 1) {
        ep = std::uint8_t(from + 8);
      } else if (diff == -16 && rank_of(from) == 6) {
        ep = std::uint8_t(from - 8);
      } else if (to == previous_ep && (diff & 1) && !captured) {
        const int victim = us == WHITE ? to - 8 : to + 8;  // python-chess removes whatever stands there
        if (board[victim]) remove_piece(victim);
      }
    }
    put_piece(to, us, m.promo ? PieceType(m.promo) : moving);
  }
  turn = std::uint8_t(~us);
  hash ^= g_zobrist_turn;
}

void Position::pass() {
  ep = NO_SQUARE;
  ++halfmove;
  ++ply;
  turn = std::uint8_t(~Color(turn));
  hash ^= g_zobrist_turn;
}

bool Position::attacked_by(Color by, int sq) const {
  const Bitboard attackers = by_color[by], occ = occupied();
  return ((pawn_attacks(~by, sq) & by_type[PAWN]) | (knight_attacks(sq) & by_type[KNIGHT]) |
          (king_attacks(sq) & by_type[KING]) | (bishop_attacks(sq, occ) & (by_type[BISHOP] | by_type[QUEEN])) |
          (rook_attacks(sq, occ) & (by_type[ROOK] | by_type[QUEEN]))) & attackers;
}

bool Position::king_capturable() const {
  const int king = king_square(~Color(turn));
  return king == NO_SQUARE || attacked_by(Color(turn), king);
}

Bitboard Position::visible_mask(Color side) const {
  const Bitboard own = by_color[side], enemy = by_color[~side], occ = own | enemy;
  Bitboard visible = own;
  for (Bitboard b = by_type[KNIGHT] & own; b;) visible |= knight_attacks(pop_lsb(b));
  for (Bitboard b = (by_type[BISHOP] | by_type[QUEEN]) & own; b;) visible |= bishop_attacks(pop_lsb(b), occ);
  for (Bitboard b = (by_type[ROOK] | by_type[QUEEN]) & own; b;) visible |= rook_attacks(pop_lsb(b), occ);
  for (Bitboard b = by_type[KING] & own; b;) visible |= king_attacks(pop_lsb(b));
  // Castling targets (g/c file) are already seen by the rook that must stand on the corner.
  const Bitboard pawns = by_type[PAWN] & own;
  const PawnPushes pushes = pawn_pushes(side, pawns, occ);
  visible |= pushes.single | pushes.twice | (pawn_attack_span(side, pawns) & enemy);
  if (side == Color(turn) && ep_capturers(*this, side))
    visible |= square_bb(ep) | square_bb(side == WHITE ? ep - 8 : ep + 8);
  return visible;
}

void Position::observation(Color side, char out[65]) const {
  const Bitboard visible = visible_mask(side);
  for (int sq = 0; sq < 64; ++sq) out[sq] = (visible >> sq) & 1 ? piece_char(board[sq]) : '?';
  out[64] = '\0';
}

void Position::board_string(char out[65]) const {
  for (int sq = 0; sq < 64; ++sq) out[sq] = piece_char(board[sq]);
  out[64] = '\0';
}

bool Position::ep_capturable() const { return ep_capturers(*this, Color(turn)) != 0; }

std::uint64_t Position::repetition_key() const { return ep_capturable() ? hash ^ g_zobrist_ep[ep] : hash; }

bool Position::same_repetition_position(const Position& other) const {
  if (turn != other.turn || castling != other.castling || by_color[WHITE] != other.by_color[WHITE]) return false;
  for (int t = PAWN; t <= KING; ++t)
    if (by_type[t] != other.by_type[t]) return false;
  const int mine = ep_capturable() ? ep : NO_SQUARE, theirs = other.ep_capturable() ? other.ep : NO_SQUARE;
  return mine == theirs;
}

std::string Position::repetition_key_string() const {
  char squares[65];
  board_string(squares);
  std::string key(squares);
  key += turn == WHITE ? "/w/" : "/b/";
  const std::size_t before = key.size();
  for (int bit = 0; bit < 4; ++bit)
    if (castling & (1 << bit)) key += CASTLING_FLAGS[bit];
  if (key.size() == before) key += '-';
  key += '/';
  if (ep_capturable()) {
    key += char('a' + file_of(ep));
    key += char('1' + rank_of(ep));
  } else {
    key += '-';
  }
  return key;
}

std::uint64_t Position::compute_hash() const {
  std::uint64_t value = g_zobrist_castling[castling];
  if (turn == BLACK) value ^= g_zobrist_turn;
  for (int sq = 0; sq < 64; ++sq)
    if (board[sq]) value ^= g_zobrist_piece[board[sq]][sq];
  return value;
}

// --------------------------------------------------------------------------- Game

const char* Outcome::result_string() const {
  switch (result) {
    case Result::WHITE_WINS: return "1-0";
    case Result::BLACK_WINS: return "0-1";
    case Result::DRAW: return "1/2-1/2";
    case Result::NONE: break;
  }
  return "*";
}

const char* Outcome::reason_string() const {
  switch (reason) {
    case Reason::KING_CAPTURABLE: return "King capturable";
    case Reason::THREEFOLD_REPETITION: return "Threefold repetition";
    case Reason::FIFTY_MOVE_RULE: return "50-move rule";
    case Reason::NO_LEGAL_MOVES: return "No legal moves";
    case Reason::MOVE_LIMIT: return "Move limit reached";
    case Reason::NONE: break;
  }
  return "";
}

Game::Game(const Position& start, int max_plies) : max_plies_(max_plies) {
  positions_.push_back(start);
  keys_.push_back(start.repetition_key());
}

void Game::push(Move m) {
  Position next = positions_.back();
  next.make(m);
  positions_.push_back(next);
  keys_.push_back(next.repetition_key());
}

void Game::pop() {
  if (positions_.size() > 1) {
    positions_.pop_back();
    keys_.pop_back();
  }
}

int Game::repetitions() const {
  const Position& current = positions_.back();
  const std::uint64_t key = keys_.back();
  const int last = int(keys_.size()) - 1;
  // Nothing before the last pawn move or capture can come back.
  const int first = current.halfmove < last ? last - current.halfmove : 0;
  int count = 1;
  for (int i = last - 2; i >= first; i -= 2)
    if (keys_[std::size_t(i)] == key && positions_[std::size_t(i)].same_repetition_position(current)) ++count;
  return count;
}

Outcome Game::rules_outcome() const {
  const Position& p = positions_.back();
  const bool white_to_move = p.turn == WHITE;
  if (p.king_capturable()) return {white_to_move ? Result::WHITE_WINS : Result::BLACK_WINS, Reason::KING_CAPTURABLE};
  if (repetitions() >= REPETITION_LIMIT) return {Result::DRAW, Reason::THREEFOLD_REPETITION};
  if (p.halfmove >= FIFTY_MOVE_HALFMOVES) return {Result::DRAW, Reason::FIFTY_MOVE_RULE};
  if (!p.has_moves()) return {white_to_move ? Result::BLACK_WINS : Result::WHITE_WINS, Reason::NO_LEGAL_MOVES};
  return {};
}

Outcome Game::outcome() const {
  const Outcome rules = rules_outcome();
  if (rules.over() || positions_.back().ply < max_plies_) return rules;
  return {Result::DRAW, Reason::MOVE_LIMIT};
}

}  // namespace fow
