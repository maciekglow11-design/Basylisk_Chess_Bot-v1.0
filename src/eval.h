#pragma once
#include "position.h"
#include "strategy.h"

namespace Eval {
    void init();

    // Static evaluation in centipawns from the point of view of the side to
    // move. `ctx` carries the optional strategic layers; when it is null (or
    // both scales are zero) the evaluation is exactly the plain NNUE/handcrafted
    // one, so the hybrid layers can never be silently required.
    int evaluate(const Position& pos, const EvalContext* ctx = nullptr);

    extern int PieceValue[PIECE_TYPE_NB];
}
