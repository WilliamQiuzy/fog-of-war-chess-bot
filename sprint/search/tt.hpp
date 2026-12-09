// Transposition table for the in-particle alpha-beta.
//
// One table belongs to one search thread.  An entry says what a search of a
// position to a given depth returned (exactly, or as a bound) and which move
// was best.  The search trusts a stored value only at exactly the depth it was
// computed for, so a table changes how fast a result is found, never the
// result; the stored move is used for ordering at any depth.  (The capture
// search at the horizon is not tabled: measured, it cost more in memory
// traffic than its few transpositions saved.)
//
// Entries stay valid across particles, depths and game moves: a value depends
// on the position and the depth alone (the caller keeps positions near the
// 50-move limit out of the table, the one place where that is not true).
//
// Each position maps to a pair of slots.  The first keeps the deepest result
// of the current call (results of earlier calls give way), the second whatever
// came last, so a burst of shallow entries cannot push out the few deep ones.
#ifndef FOW_SEARCH_TT_HPP
#define FOW_SEARCH_TT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "../engine/fow.hpp"

namespace fowsearch {

enum class Bound : std::uint8_t { NONE = 0, EXACT, LOWER, UPPER };

struct TableEntry {
  std::uint64_t key = 0;
  std::int16_t value = 0;  // relative to the node: forced wins are stored as distance from here
  std::uint8_t depth = 0;
  Bound bound = Bound::NONE;
  std::uint8_t age = 0;    // the call that wrote it
  fow::Move move;
};

class TranspositionTable {
 public:
  // Pairs of slots a table of that size holds: a power of two, at least 1024.
  static std::size_t buckets_for(std::size_t megabytes) {
    std::size_t buckets = 1024;
    while (buckets * 4 * sizeof(TableEntry) <= megabytes * (std::size_t(1) << 20)) buckets *= 2;
    return buckets;
  }

  explicit TranspositionTable(std::size_t megabytes) : entries_(2 * buckets_for(megabytes)) {}

  std::size_t buckets() const { return entries_.size() / 2; }

  // Call once per search: results of earlier searches stop being protected.
  void new_search() { ++age_; }

  // The result stored for `key` at exactly `depth`, or null.  `move` receives
  // the best move known for the position from any depth (unchanged if none).
  const TableEntry* probe(std::uint64_t key, int depth, fow::Move& move) const {
    const TableEntry* slot = &entries_[2 * (key & (buckets() - 1))];
    const TableEntry* found = nullptr;
    for (int i = 1; i >= 0; --i) {  // the deeper slot last: its move wins
      if (slot[i].bound == Bound::NONE || slot[i].key != key) continue;
      if (!slot[i].move.is_null()) move = slot[i].move;
      if (slot[i].depth == depth) found = &slot[i];
    }
    return found;
  }

  void store(std::uint64_t key, int depth, int value, Bound bound, fow::Move move) {
    TableEntry* slot = &entries_[2 * (key & (buckets() - 1))];
    TableEntry* target = nullptr;
    for (int i = 0; i < 2 && target == nullptr; ++i)
      if (slot[i].bound != Bound::NONE && slot[i].key == key && slot[i].depth == depth) target = &slot[i];
    if (target == nullptr) {
      const bool takes_first = slot[0].bound == Bound::NONE || slot[0].age != age_ || depth >= slot[0].depth;
      target = takes_first ? &slot[0] : &slot[1];
    }
    target->key = key;
    target->value = std::int16_t(value);
    target->depth = std::uint8_t(depth);
    target->bound = bound;
    target->age = age_;
    target->move = move;
  }

 private:
  std::vector<TableEntry> entries_;
  std::uint8_t age_ = 0;
};

}  // namespace fowsearch

#endif  // FOW_SEARCH_TT_HPP
