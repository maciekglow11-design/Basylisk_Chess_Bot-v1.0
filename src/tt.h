#pragma once
#include "types.h"
#include <array>
#include <cstdint>
#include <mutex>
#include <vector>


struct TTEntry {
    uint64_t key = 0;
    uint32_t move = 0;
    int16_t value = 0;
    int16_t eval = 0;
    uint8_t depth = 0;
    uint8_t bound = 0;   // 0: brak, 1: dokładna, 2: dolna, 3: górna
    uint8_t generation = 0;
};

class TranspositionTable {
public:
    void resize(size_t mb);
    void clear();
    void new_search() { ++generation; }
    bool empty() const { return table.empty(); }
    TTEntry probe(uint64_t key, bool& found);

    void store(uint64_t key, int depth, int value, int bound, Move move, int eval);
private:
    std::vector<TTEntry> table;
    size_t mask = 0;
    uint8_t generation = 0;
    std::array<std::mutex, 4096> stripes;

};

extern TranspositionTable TT;
