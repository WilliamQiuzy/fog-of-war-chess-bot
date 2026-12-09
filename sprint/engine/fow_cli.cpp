// Command-line front end for the Fog-of-War rules engine.
//
//   fow_cli replay            one game per stdin line: [maxplies N] [fen <6 fields>] move*
//   fow_cli perft D [fen...]  size of the pseudo-legal move tree
//   fow_cli bench [seconds]   random-playout and perft throughput
//   fow_cli selftest [games]  internal consistency checks (see fow_selftest.cpp)
//
// replay prints tab-separated lines, one per ply including ply 0:
//   game <index>
//   ply <ply> <board> <w|b> <white view> <black view> <result|*> <reason|->
//       <repetitions> <exact key> <zobrist key> <halfmove> <sorted moves>   (same line)
//   end <index> <ok | error text>
// It keeps replaying after a terminal position so that those can be compared too.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "fow.hpp"
#include "fow_selftest.hpp"

namespace {

using fow::Game;
using fow::Move;
using fow::Position;

constexpr double DEFAULT_BENCH_SECONDS = 1.0;
constexpr int DEFAULT_SELFTEST_GAMES = 2000;
constexpr int FEN_FIELDS = 6;
constexpr int MAX_PERFT_DEPTH = 12;

std::vector<std::string> split(const std::string& line) {
  std::vector<std::string> tokens;
  std::size_t pos = 0;
  while (pos < line.size()) {
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t' || line[pos] == '\r')) ++pos;
    std::size_t end = pos;
    while (end < line.size() && line[end] != ' ' && line[end] != '\t' && line[end] != '\r') ++end;
    if (end > pos) tokens.push_back(line.substr(pos, end - pos));
    pos = end;
  }
  return tokens;
}

bool parse_int(const std::string& text, int& out) {
  if (text.empty() || text.size() > 9) return false;
  int value = 0;
  for (const char ch : text) {
    if (ch < '0' || ch > '9') return false;
    value = value * 10 + (ch - '0');
  }
  out = value;
  return true;
}

void append_ply(std::string& out, const Game& game) {
  const Position& p = game.position();
  char squares[65], white[65], black[65];
  p.board_string(squares);
  p.observation(fow::WHITE, white);
  p.observation(fow::BLACK, black);
  const fow::Outcome outcome = game.outcome();

  Move moves[fow::MAX_MOVES];
  const int count = p.gen_moves(moves);
  std::vector<std::string> names;
  names.reserve(std::size_t(count));
  for (int i = 0; i < count; ++i) names.push_back(moves[i].uci());
  std::sort(names.begin(), names.end());

  char numbers[96];
  out += "ply\t";
  out += std::to_string(p.ply);
  out += '\t';
  out += squares;
  out += p.turn == fow::WHITE ? "\tw\t" : "\tb\t";
  out += white;
  out += '\t';
  out += black;
  out += '\t';
  out += outcome.result_string();
  out += '\t';
  out += outcome.over() ? outcome.reason_string() : "-";
  std::snprintf(numbers, sizeof numbers, "\t%d\t", game.repetitions());
  out += numbers;
  out += p.repetition_key_string();
  std::snprintf(numbers, sizeof numbers, "\t%016llx\t%d\t", static_cast<unsigned long long>(p.repetition_key()),
                int(p.halfmove));
  out += numbers;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i) out += ' ';
    out += names[i];
  }
  out += '\n';
}

// Reads the optional "maxplies N" and "fen ..." prefixes; returns an error text or "".
std::string parse_setup(const std::vector<std::string>& tokens, std::size_t& next, Position& start, int& max_plies) {
  if (next < tokens.size() && tokens[next] == "maxplies") {
    if (next + 1 >= tokens.size() || !parse_int(tokens[next + 1], max_plies)) return "bad maxplies";
    next += 2;
  }
  if (next < tokens.size() && tokens[next] == "fen") {
    if (next + FEN_FIELDS >= tokens.size()) return "bad fen: expected 6 fields";
    std::string fen;
    for (int i = 1; i <= FEN_FIELDS; ++i) fen += (i > 1 ? " " : "") + tokens[next + std::size_t(i)];
    if (!Position::from_fen(fen, start)) return "bad fen: " + fen;
    next += FEN_FIELDS + 1;
  }
  return "";
}

void replay_line(const std::string& line, long index, std::string& out) {
  const std::vector<std::string> tokens = split(line);
  std::size_t next = 0;
  Position start = Position::startpos();
  int max_plies = fow::DEFAULT_MAX_PLIES;
  out += "game\t" + std::to_string(index) + "\n";
  std::string status = parse_setup(tokens, next, start, max_plies);
  if (status.empty()) {
    Game game(start, max_plies);
    append_ply(out, game);
    for (; next < tokens.size(); ++next) {
      Move move;
      if (!Move::parse(tokens[next], move) || !game.position().is_pseudo_legal(move)) {
        status = "illegal move " + tokens[next] + " at ply " + std::to_string(game.position().ply);
        break;
      }
      game.push(move);
      append_ply(out, game);
    }
  }
  out += "end\t" + std::to_string(index) + "\t" + (status.empty() ? "ok" : status) + "\n";
}

int run_replay() {
  std::string line, out;
  long index = 0;
  while (std::getline(std::cin, line)) {
    out.clear();
    replay_line(line, index++, out);
    std::fwrite(out.data(), 1, out.size(), stdout);
  }
  return 0;
}

std::uint64_t perft(const Position& p, int depth) {
  if (depth == 0) return 1;
  Move moves[fow::MAX_MOVES];
  const int count = p.gen_moves(moves);
  std::uint64_t nodes = 0;
  for (int i = 0; i < count; ++i) {
    Position next = p;
    next.make(moves[i]);
    nodes += perft(next, depth - 1);
  }
  return nodes;
}

int run_perft(int argc, char** argv) {
  int depth = 0;
  if (argc < 3 || !parse_int(argv[2], depth) || depth > MAX_PERFT_DEPTH) {
    std::fprintf(stderr, "usage: fow_cli perft <depth 0..%d> [fen]\n", MAX_PERFT_DEPTH);
    return 2;
  }
  Position start = Position::startpos();
  if (argc > 3) {
    std::string fen;
    for (int i = 3; i < argc; ++i) fen += std::string(i > 3 ? " " : "") + argv[i];
    if (!Position::from_fen(fen, start)) {
      std::fprintf(stderr, "bad fen: %s\n", fen.c_str());
      return 2;
    }
  }
  std::printf("perft\t%d\t%llu\n", depth, static_cast<unsigned long long>(perft(start, depth)));
  return 0;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Uniformly random games under the full referee loop; optionally also builds
// both observations every ply, which is what the referee does per move.
void bench_playouts(double seconds, bool with_observations) {
  fow::selftest::Rng rng(0x5EEDF00DULL);
  const auto start = std::chrono::steady_clock::now();
  long long plies = 0, games = 0;
  char view[65];
  Move moves[fow::MAX_MOVES];
  do {
    Game game;
    while (!game.outcome().over()) {
      const Position& p = game.position();
      if (with_observations) {
        p.observation(fow::WHITE, view);
        p.observation(fow::BLACK, view);
      }
      const int count = p.gen_moves(moves);
      game.push(moves[rng.below(std::uint64_t(count))]);
      ++plies;
    }
    ++games;
  } while (seconds_since(start) < seconds);
  const double elapsed = seconds_since(start);
  std::printf("%s\t%.0f\tgames=%lld plies=%lld seconds=%.3f\n",
              with_observations ? "playout_with_observations_plies_per_sec" : "playout_plies_per_sec",
              double(plies) / elapsed, games, plies, elapsed);
}

void bench_perft(double seconds) {
  const Position start = Position::startpos();
  for (int depth = 1; depth <= MAX_PERFT_DEPTH; ++depth) {
    const auto began = std::chrono::steady_clock::now();
    const std::uint64_t nodes = perft(start, depth);
    const double elapsed = seconds_since(began);
    if (elapsed >= seconds / 4 || depth == MAX_PERFT_DEPTH) {  // the next depth would take ~30x longer
      std::printf("perft_nodes_per_sec\t%.0f\tdepth=%d nodes=%llu seconds=%.3f\n", double(nodes) / elapsed, depth,
                  static_cast<unsigned long long>(nodes), elapsed);
      return;
    }
  }
}

int run_bench(int argc, char** argv) {
  const double seconds = argc > 2 ? std::atof(argv[2]) : DEFAULT_BENCH_SECONDS;
  if (!(seconds > 0)) {
    std::fprintf(stderr, "usage: fow_cli bench [seconds > 0]\n");
    return 2;
  }
  bench_playouts(seconds, false);
  bench_playouts(seconds, true);
  bench_perft(seconds);
  return 0;
}

int run_selftest(int argc, char** argv) {
  int games = DEFAULT_SELFTEST_GAMES;
  if (argc > 2 && !parse_int(argv[2], games)) {
    std::fprintf(stderr, "usage: fow_cli selftest [games]\n");
    return 2;
  }
  const std::string failure = fow::selftest::run(games);
  if (!failure.empty()) {
    std::printf("selftest FAILED: %s\n", failure.c_str());
    return 1;
  }
  std::printf("selftest ok\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  fow::init();
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "replay") return run_replay();
  if (mode == "perft") return run_perft(argc, argv);
  if (mode == "bench") return run_bench(argc, argv);
  if (mode == "selftest") return run_selftest(argc, argv);
  std::fprintf(stderr, "usage: fow_cli replay | perft <depth> [fen] | bench [seconds] | selftest [games]\n");
  return 2;
}
