// tbprobe.h
#pragma once
#include "position.h"

namespace Tablebases {
    void init(const std::string& path);
    bool available();
    // Zwraca wynik w jednostkach centypionowych, lub INT32_MIN jeśli brak
    int probe_wdl(const Position& pos, int& success);
    int probe_dtz(const Position& pos, int& success);
    Move probe_root(const Position& pos, int& score, int& success);
    int max_cardinality();
}