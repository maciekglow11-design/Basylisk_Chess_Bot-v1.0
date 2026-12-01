#include "eval.h"
#include "nnue.h"
#include <algorithm>
#include <cstdlib>

namespace Eval {
    int PieceValue[PIECE_TYPE_NB] = { 100, 320, 330, 500, 900, 0 };

    // Uproszczone PSQT (piece-square tables) – wartości dla białych
    static int PSQT[PIECE_TYPE_NB][64] = {};

    void init() {
        // Przykładowe tabele (można rozbudować)
        for (int i = 0; i < 64; ++i) {
            int r = i / 8, f = i % 8;
            PSQT[PAWN][i] = (r - 1) * 10 + (f >= 3 && f <= 4 ? 5 : 0);
            PSQT[KNIGHT][i] = 30 - std::abs(r - 4) * 5 - std::abs(f - 4) * 5;
            PSQT[BISHOP][i] = 20 - std::abs(r - 4) * 5;
            PSQT[ROOK][i] = 10 - std::abs(r - 4) * 2;
            PSQT[QUEEN][i] = 5;
            PSQT[KING][i] = (r < 2 ? 30 : 0) - std::abs(f - 4) * 10;
        }
    }

    static int evaluate_pawns(const Position& pos, Color c) {
        int score = 0;
        Bitboard pawns = pos.pieces(PAWN, c);
        while (pawns) {
            Square s = pop_lsb(pawns);
            int r = s / 8, f = s % 8;
            // Pionki wolne
            Bitboard front = 0;
            if (c == WHITE) {
                for (int rr = r + 1; rr < 8; ++rr) front |= 0xFFULL << (rr * 8);
            } else {
                for (int rr = r - 1; rr >= 0; --rr) front |= 0xFFULL << (rr * 8);
            }
            const Bitboard adjacent_files =
                (f > 0 ? 0x0101010101010101ULL << (f - 1) : 0)
              | (0x0101010101010101ULL << f)
              | (f < 7 ? 0x0101010101010101ULL << (f + 1) : 0);
            const bool passed = !(pos.pieces(PAWN, ~c) & front & adjacent_files);
            if (passed) score += 20 + (c == WHITE ? r : 7 - r) * 10;
            // Izolowane
            Bitboard adj = 0;
            if (f > 0) adj |= 0x0101010101010101ULL << (f - 1);
            if (f < 7) adj |= 0x0101010101010101ULL << (f + 1);
            if (!(pos.pieces(PAWN, c) & adj)) score -= 15;
        }
        return score;
    }

    static int evaluate_mobility(const Position& pos, Color c) {
        int score = 0;
        Bitboard occ = pos.occupancy();
        for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
            Bitboard pieces = pos.pieces(pt, c);
            while (pieces) {
                Square s = pop_lsb(pieces);
                score += popcount(pos.attacks_from(pt, s, occ) & ~pos.pieces(c)) * 2;
            }
        }
        return score;
    }

    static int castling_phase(const Position& pos) {
        int material = 0;
        for (PieceType type : {PAWN, KNIGHT, BISHOP, ROOK, QUEEN})
            material += PieceValue[type] * popcount(pos.pieces(type));
        return std::clamp(material * 100 / 8000, 0, 100);
    }

    static int castling_development_bonus(const Position& pos, Color color, int phase) {
        if (!phase)
            return 0;

        const bool white = color == WHITE;
        const Square home = white ? SQ_E1 : SQ_E8;
        const Square king = pos.king_square(color);
        const Piece rook = make_piece(color, ROOK);
        const int rights = pos.castling_rights();
        const int kingside_right = white ? 1 : 4;
        const int queenside_right = white ? 2 : 8;
        int bonus = 0;

        if (king == home) {
            bool can_castle_now = false;
            const Bitboard occupied = pos.occupancy();
            const bool king_safe = !pos.is_attacked(home, ~color);

            if ((rights & kingside_right)
                && pos.piece_on(white ? SQ_H1 : SQ_H8) == rook) {
                bonus += 20;
                const Square transit = white ? SQ_F1 : SQ_F8;
                const Square destination = white ? SQ_G1 : SQ_G8;
                if (king_safe
                    && !(occupied & (square_bb(transit) | square_bb(destination)))
                    && !pos.is_attacked(transit, ~color)
                    && !pos.is_attacked(destination, ~color))
                    can_castle_now = true;
            }
            if ((rights & queenside_right)
                && pos.piece_on(white ? SQ_A1 : SQ_A8) == rook) {
                bonus += 20;
                const Square transit = white ? SQ_D1 : SQ_D8;
                const Square destination = white ? SQ_C1 : SQ_C8;
                const Square b_file = white ? SQ_B1 : SQ_B8;
                if (king_safe
                    && !(occupied & (square_bb(transit) | square_bb(destination)
                                     | square_bb(b_file)))
                    && !pos.is_attacked(transit, ~color)
                    && !pos.is_attacked(destination, ~color))
                    can_castle_now = true;
            }
            if (can_castle_now)
                bonus += 20;
        } else if ((king == (white ? SQ_G1 : SQ_G8)
                    && pos.piece_on(white ? SQ_F1 : SQ_F8) == rook)
                   || (king == (white ? SQ_C1 : SQ_C8)
                       && pos.piece_on(white ? SQ_D1 : SQ_D8) == rook)) {
            bonus = 70;
        }

        return bonus * phase / 100;
    }

    int evaluate(const Position& pos) {
        const int phase = castling_phase(pos);
        const int castlingBonus[2] = {
            castling_development_bonus(pos, WHITE, phase),
            castling_development_bonus(pos, BLACK, phase),
        };
        // NNUE does not encode castling rights, so add their value on top.
        if (NNUE::is_loaded()) {
            const int castlingEval = castlingBonus[WHITE] - castlingBonus[BLACK];
            // NNUE already returns a side-to-move score; orient only the handcrafted bonus.
            return NNUE::evaluate(pos)
                + (pos.side_to_move() == WHITE ? castlingEval : -castlingEval);
        }

        int score[2] = {0, 0};

        for (Color c : {WHITE, BLACK}) {
            for (int p = PAWN; p <= KING; ++p) {
                const PieceType pt = PieceType(p);
                Bitboard b = pos.pieces(pt, c);
                while (b) {
                    Square s = pop_lsb(b);
                    int idx = (c == WHITE) ? s : (s ^ 56); // odbicie dla czarnych
                    score[c] += PieceValue[pt] + PSQT[pt][idx];
                }
            }
            score[c] += evaluate_pawns(pos, c);
            score[c] += evaluate_mobility(pos, c);
            score[c] += castlingBonus[c];
            // Bezpieczeństwo króla
            Square ksq = pos.king_square(c);
            int kr = ksq / 8;
            if (c == WHITE && kr < 2) score[c] += 20;
            if (c == BLACK && kr > 5) score[c] += 20;
            // Para gońców
            if (popcount(pos.pieces(BISHOP, c)) >= 2) score[c] += 30;
        }
        int eval = score[WHITE] - score[BLACK];
        return (pos.side_to_move() == WHITE) ? eval : -eval;
    }
}
