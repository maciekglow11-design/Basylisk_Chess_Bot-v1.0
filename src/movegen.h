#pragma once
#include "position.h"

namespace MoveGen {
    int generate_legal(Position& pos, Move* list);
    int generate_pseudo(const Position& pos, Move* list, bool captures_only = false);
}