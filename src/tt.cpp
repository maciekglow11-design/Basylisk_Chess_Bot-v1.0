#include "tt.h"
#include <algorithm>

TranspositionTable TT;

void TranspositionTable::resize(size_t mb) {
    mb = std::max<size_t>(mb, 1);
    const size_t entries = (mb * 1024 * 1024) / sizeof(TTEntry);
    size_t size = 1;
    while (size <= entries / 2) size <<= 1;
    table.assign(size, TTEntry{});
    mask = size - 1;
}

void TranspositionTable::clear() {
    std::fill(table.begin(), table.end(), TTEntry{});
}

TTEntry TranspositionTable::probe(uint64_t key, bool& found) {
    if (table.empty())
        resize(1);
    const size_t index = key & mask;
    std::lock_guard<std::mutex> lock(stripes[index % stripes.size()]);
    const TTEntry entry = table[index];
    found = (entry.bound != 0 && entry.key == key);
    return entry;
}


void TranspositionTable::store(uint64_t key, int depth, int value, int bound, Move move,
                               int eval) {
    if (table.empty())
        resize(1);
    const size_t index = key & mask;
    std::lock_guard<std::mutex> lock(stripes[index % stripes.size()]);
    TTEntry& entry = table[index];

    // Keep useful deep entries unless the replacement is newer or exact.
    if (entry.key == key && depth < entry.depth && bound != 1)
        return;
    if (entry.key != key && entry.generation == generation && depth < entry.depth - 2)
        return;

    entry.move = move.data;
    entry.value = int16_t(value);
    entry.eval = int16_t(eval);
    entry.depth = uint8_t(std::clamp(depth, 0, 255));
    entry.bound = uint8_t(bound);
    entry.generation = generation;
    entry.key = key;

}
