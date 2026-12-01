#include "movegen.h"

namespace {

void add_promotions(Move*& list, Square from, Square to) {
    list[0] = Move(from, to, 1); // queen
    list[1] = Move(from, to, 2); // rook
    list[2] = Move(from, to, 3); // bishop
    list[3] = Move(from, to, 4); // knight
    list += 4;
}

}

int MoveGen::generate_pseudo(const Position& pos, Move* list, bool captures_only) {
    Move* const start = list;
    const Color us = pos.side_to_move();
    const Bitboard occ = pos.occupancy();
    const Bitboard own = pos.pieces(us);
    const Bitboard enemies = pos.pieces(~us);
    const Bitboard capturable = enemies & ~pos.pieces(KING);
    const int push = us == WHITE ? 8 : -8;
    const int start_rank = us == WHITE ? 1 : 6;
    const Bitboard promotion_rank = us == WHITE
        ? 0x00FF000000000000ULL : 0x000000000000FF00ULL;

    Bitboard pawns = pos.pieces(PAWN, us);
    Bitboard ordinary_pawns = pawns & ~promotion_rank;
    while (ordinary_pawns) {
        const Square from = pop_lsb(ordinary_pawns);
        const Square to = from + push;
        if (!captures_only && !(occ & square_bb(to))) {
            *list++ = Move(from, to);
            const Square double_to = to + push;
            if (from / 8 == start_rank && !(occ & square_bb(double_to)))
                *list++ = Move(from, double_to, 0, FLAG_DOUBLE_PAWN);
        }

        Bitboard captures = Bitboards::PawnAttacks[us][from] & capturable;
        while (captures)
            *list++ = Move(from, pop_lsb(captures));

        const Square ep = pos.ep_square();
        if (ep != SQ_NONE && (Bitboards::PawnAttacks[us][from] & square_bb(ep)))
            *list++ = Move(from, ep, 0, FLAG_EN_PASSANT);
    }

    Bitboard promotion_pawns = pawns & promotion_rank;
    while (promotion_pawns) {
        const Square from = pop_lsb(promotion_pawns);
        const Square to = from + push;
        if (!(occ & square_bb(to)))
            add_promotions(list, from, to);

        Bitboard captures = Bitboards::PawnAttacks[us][from] & capturable;
        while (captures)
            add_promotions(list, from, pop_lsb(captures));
    }

    Bitboard knights = pos.pieces(KNIGHT, us);
    while (knights) {
        const Square from = pop_lsb(knights);
        Bitboard targets = Bitboards::KnightAttacks[from] & ~own & ~pos.pieces(KING, ~us);
        if (captures_only) targets &= capturable;
        while (targets)
            *list++ = Move(from, pop_lsb(targets));
    }

    for (PieceType pt : {BISHOP, ROOK, QUEEN}) {
        Bitboard pieces = pos.pieces(pt, us);
        while (pieces) {
            const Square from = pop_lsb(pieces);
            Bitboard targets = pos.attacks_from(pt, from, occ) & ~own & ~pos.pieces(KING, ~us);
            if (captures_only) targets &= capturable;
            while (targets)
                *list++ = Move(from, pop_lsb(targets));
        }
    }

    const Square king = pos.king_square(us);
    Bitboard king_targets = Bitboards::KingAttacks[king] & ~own & ~pos.pieces(KING, ~us);
    if (captures_only) king_targets &= capturable;
    while (king_targets)
        *list++ = Move(king, pop_lsb(king_targets));

    if (!captures_only) {
        if (us == WHITE) {
            if ((pos.castling_rights() & 1)
                && pos.piece_on(SQ_H1) == make_piece(WHITE, ROOK)
                && !(occ & (square_bb(SQ_F1) | square_bb(SQ_G1))))
                *list++ = Move(SQ_E1, SQ_G1, 0, FLAG_CASTLE);
            if ((pos.castling_rights() & 2)
                && pos.piece_on(SQ_A1) == make_piece(WHITE, ROOK)
                && !(occ & (square_bb(SQ_B1) | square_bb(SQ_C1) | square_bb(SQ_D1))))
                *list++ = Move(SQ_E1, SQ_C1, 0, FLAG_CASTLE);
        } else {
            if ((pos.castling_rights() & 4)
                && pos.piece_on(SQ_H8) == make_piece(BLACK, ROOK)
                && !(occ & (square_bb(SQ_F8) | square_bb(SQ_G8))))
                *list++ = Move(SQ_E8, SQ_G8, 0, FLAG_CASTLE);
            if ((pos.castling_rights() & 8)
                && pos.piece_on(SQ_A8) == make_piece(BLACK, ROOK)
                && !(occ & (square_bb(SQ_B8) | square_bb(SQ_C8) | square_bb(SQ_D8))))
                *list++ = Move(SQ_E8, SQ_C8, 0, FLAG_CASTLE);
        }
    }

    return int(list - start);
}

int MoveGen::generate_legal(Position& pos, Move* list) {
    Move pseudo[MAX_MOVES];
    const int count = generate_pseudo(pos, pseudo);
    int legal_count = 0;

    for (int i = 0; i < count; ++i) {
        const Move move = pseudo[i];
        if (move.flags() == FLAG_CASTLE && !pos.legal(move))
            continue;

        const Color us = pos.side_to_move();
        pos.make_move(move);
        const bool legal = !pos.is_attacked(pos.king_square(us), pos.side_to_move());
        pos.unmake_move(move);
        if (legal)
            list[legal_count++] = move;
    }

    return legal_count;
}
