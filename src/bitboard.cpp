#include "bitboard.h"
#include <cstdlib>
#include <random>
#include <cstring>
#include <algorithm>

namespace Bitboards {
    Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
    Bitboard KnightAttacks[SQUARE_NB];
    Bitboard KingAttacks[SQUARE_NB];
    Bitboard Between[SQUARE_NB][SQUARE_NB];
    Bitboard Line[SQUARE_NB][SQUARE_NB];
    Bitboard RookAttacks[SQUARE_NB][4096];
    Bitboard BishopAttacks[SQUARE_NB][512];

    // --- Magic structure ---
    struct Magic {
        Bitboard mask;
        Bitboard magic;
        Bitboard* attacks;
        int shift;
    };

    Magic RookMagics[SQUARE_NB];
    Magic BishopMagics[SQUARE_NB];

    static Bitboard sliding_attack(int dirs[4][2], Square sq, Bitboard occ) {
        Bitboard attacks = 0;
        for (int i = 0; i < 4; ++i) {
            int r = sq / 8 + dirs[i][0];
            int f = sq % 8 + dirs[i][1];
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                Square t = Square(r * 8 + f);
                attacks |= square_bb(t);
                if (occ & square_bb(t)) break;
                r += dirs[i][0];
                f += dirs[i][1];
            }
        }
        return attacks;
    }

    static Bitboard sliding_mask(Square sq, int dirs[4][2]) {
        Bitboard mask = 0;
        for (int i = 0; i < 4; ++i) {
            int r = sq / 8;
            int f = sq % 8;
            while (true) {
                const int next_r = r + dirs[i][0];
                const int next_f = f + dirs[i][1];
                const int after_r = next_r + dirs[i][0];
                const int after_f = next_f + dirs[i][1];
                if (next_r < 0 || next_r >= 8 || next_f < 0 || next_f >= 8)
                    break;
                // The final edge square on each ray is never needed in a magic index.
                if (after_r < 0 || after_r >= 8 || after_f < 0 || after_f >= 8)
                    break;
                mask |= square_bb(Square(next_r * 8 + next_f));
                r = next_r;
                f = next_f;
            }
        }
        return mask;
    }

    static Bitboard index_to_occupancy(int index, Bitboard mask) {
        Bitboard occ = 0;
        int bits = popcount(mask);
        for (int i = 0; i < bits; ++i) {
            Square s = pop_lsb(mask);
            if (index & (1 << i)) occ |= square_bb(s);
        }
        return occ;
    }

    static void init_magics(bool rook) {
        Magic* magics = rook ? RookMagics : BishopMagics;
        Bitboard* table = rook ? &RookAttacks[0][0] : &BishopAttacks[0][0];
        int table_size = rook ? 4096 : 512;

        std::mt19937_64 rng(0x1234567890ABCDEFULL + (rook ? 1 : 0));
        int dirs_rook[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};
        int dirs_bishop[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
        int (*dirs)[2] = rook ? dirs_rook : dirs_bishop;

        for (Square sq = 0; sq < 64; ++sq) {
            Bitboard mask = sliding_mask(sq, dirs);
            int bits = popcount(mask);
            int size = 1 << bits;
            Bitboard occs[4096];
            for (int i = 0; i < size; ++i)
                occs[i] = index_to_occupancy(i, mask);

            Bitboard attacks[4096];
            for (int i = 0; i < size; ++i)
                attacks[i] = sliding_attack(dirs, sq, occs[i]);

            // znajdź magic
            Bitboard magic = 0;
            int shift = 64 - bits;
            while (true) {
                magic = rng() & rng() & rng();
                if (popcount((mask * magic) >> 56) < 6) continue;

                Bitboard used[4096] = {};
                bool ok = true;
                for (int i = 0; i < size; ++i) {
                    int idx = (occs[i] * magic) >> shift;
                    if (used[idx] == 0)
                        used[idx] = attacks[i];
                    else if (used[idx] != attacks[i]) {
                        ok = false; break;
                    }
                }
                if (ok) break;
            }

            magics[sq].mask = mask;
            magics[sq].magic = magic;
            magics[sq].shift = shift;
            magics[sq].attacks = table + sq * table_size;

            // wypełnij tablicę ataków
            for (int i = 0; i < size; ++i) {
                int idx = (occs[i] * magic) >> shift;
                magics[sq].attacks[idx] = attacks[i];
            }
        }
    }

    void init() {
        static bool initialized = false;
        if (initialized) return;

        // Ataki pionków
        for (Square sq = 0; sq < 64; ++sq) {
            Bitboard b = square_bb(sq);
            Bitboard w = ((b << 7) & ~0x8080808080808080ULL) | ((b << 9) & ~0x0101010101010101ULL);
            Bitboard bl = ((b >> 7) & ~0x0101010101010101ULL) | ((b >> 9) & ~0x8080808080808080ULL);
            PawnAttacks[WHITE][sq] = w;
            PawnAttacks[BLACK][sq] = bl;
        }

        // Ataki skoczków i króla
        int knight_d[8][2] = {{2,1},{2,-1},{-2,1},{-2,-1},{1,2},{1,-2},{-1,2},{-1,-2}};
        int king_d[8][2] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
        for (Square sq = 0; sq < 64; ++sq) {
            int r = sq / 8, f = sq % 8;
            Bitboard n = 0, k = 0;
            for (auto& d : knight_d) {
                int rr = r + d[0], ff = f + d[1];
                if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) n |= square_bb(Square(rr*8+ff));
            }
            for (auto& d : king_d) {
                int rr = r + d[0], ff = f + d[1];
                if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) k |= square_bb(Square(rr*8+ff));
            }
            KnightAttacks[sq] = n;
            KingAttacks[sq] = k;
        }

        init_magics(true);  // wieże
        init_magics(false); // gońce

        // Geometric between/line tables used for check evasion.
        for (Square a = 0; a < 64; ++a) {
            for (Square b = 0; b < 64; ++b) {
                Between[a][b] = 0;
                Line[a][b] = 0;
                if (a == b) continue;

                const int ar = a / 8, af = a % 8;
                const int br = b / 8, bf = b % 8;
                const int dr = br - ar, df = bf - af;
                const bool aligned = dr == 0 || df == 0 || std::abs(dr) == std::abs(df);
                if (!aligned) continue;

                const int step_r = (dr > 0) - (dr < 0);
                const int step_f = (df > 0) - (df < 0);
                int r = ar + step_r, f = af + step_f;
                while (r != br || f != bf) {
                    Between[a][b] |= square_bb(Square(r * 8 + f));
                    r += step_r;
                    f += step_f;
                }

                r = ar;
                f = af;
                while (r - step_r >= 0 && r - step_r < 8
                    && f - step_f >= 0 && f - step_f < 8) {
                    r -= step_r;
                    f -= step_f;
                }
                while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                    Line[a][b] |= square_bb(Square(r * 8 + f));
                    r += step_r;
                    f += step_f;
                }
            }
        }
        initialized = true;
    }
}

Bitboard rook_attacks(Square s, Bitboard occ) {
    auto& m = Bitboards::RookMagics[s];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}
Bitboard bishop_attacks(Square s, Bitboard occ) {
    auto& m = Bitboards::BishopMagics[s];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
}