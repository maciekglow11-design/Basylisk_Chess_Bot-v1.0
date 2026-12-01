#pragma once
#include "position.h"

namespace Eval {
    void init();
    int evaluate(const Position& pos);
    extern int PieceValue[PIECE_TYPE_NB];
}