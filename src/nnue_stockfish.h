#pragma once

#include "position.h"

#include <string>

namespace NNUE::Stockfish2026 {
    constexpr unsigned kFileVersion = 0x6A448AFAu;

    bool load_network(const std::string& filename);
    void unload_network();
    bool is_loaded();
    const std::string& loaded_file();
    const std::string& error();
    std::string status();
    void ensure(const Position& pos);
    int evaluate(const Position& pos);
}
