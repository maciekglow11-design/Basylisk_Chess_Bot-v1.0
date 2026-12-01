#pragma once
#include "types.h"
#include <bit>

namespace Bitboards {
    void init();
    extern Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
    extern Bitboard KnightAttacks[SQUARE_NB];
    extern Bitboard KingAttacks[SQUARE_NB];
    extern Bitboard Between[SQUARE_NB][SQUARE_NB];
    extern Bitboard Line[SQUARE_NB][SQUARE_NB];
    extern Bitboard RookAttacks[SQUARE_NB][4096];
    extern Bitboard BishopAttacks[SQUARE_NB][512];
}

inline Bitboard square_bb(Square s) { return 1ULL << s; }
inline bool test_bit(Bitboard b, Square s) { return b & square_bb(s); }
inline void set_bit(Bitboard& b, Square s) { b |= square_bb(s); }
inline void clear_bit(Bitboard& b, Square s) { b &= ~square_bb(s); }

inline Square lsb(Bitboard b) { return Square(std::countr_zero(b)); }
inline int popcount(Bitboard b) { return std::popcount(b); }
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;
    return s;
}

// Ataki magiczne
Bitboard rook_attacks(Square s, Bitboard occ);
Bitboard bishop_attacks(Square s, Bitboard occ);
inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return rook_attacks(s, occ) | bishop_attacks(s, occ);
}