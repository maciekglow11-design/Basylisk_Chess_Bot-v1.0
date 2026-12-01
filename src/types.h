#pragma once
#include <cstdint>
#include <string>

using Bitboard = uint64_t;
using Square = int;
using Piece = int;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;
constexpr int MAX_GAME_PLY = 2048;

enum Color : int { WHITE, BLACK, COLOR_NB };
enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, PIECE_TYPE_NB };
enum PieceEnum : int {
    W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    PIECE_NB = 12, NO_PIECE = 12
};

enum SquareEnum : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64, SQUARE_NB = 64
};

struct Move {
    uint32_t data = 0;
    Move() = default;
    constexpr Move(uint32_t d) : data(d) {}
    Move(Square from, Square to, int promo = 0, int flags = 0)
        : data((uint32_t(from) & 0x3F) | ((uint32_t(to) & 0x3F) << 6)
             | ((uint32_t(promo) & 0x7) << 12) | ((uint32_t(flags) & 0x7) << 15)) {}
    Square from() const { return data & 0x3F; }
    Square to()   const { return (data >> 6) & 0x3F; }
    int    promo()const { return (data >> 12) & 0x7; }
    int    flags()const { return (data >> 15) & 0x7; }
    bool   is_none() const { return data == 0; }
    explicit operator bool() const { return data != 0; }
    bool operator==(const Move& o) const { return data == o.data; }
};
inline constexpr Move MOVE_NONE(0);
inline constexpr Move MOVE_NULL(0xFFFFFFFFU);

enum MoveFlag {
    FLAG_NONE = 0,
    FLAG_EN_PASSANT = 1,
    FLAG_CASTLE = 2,
    FLAG_DOUBLE_PAWN = 3
};

inline Color operator~(Color c) { return Color(c ^ 1); }
inline int piece_type(Piece p) { return p < 6 ? p : p - 6; }
inline Color piece_color(Piece p) { return p < 6 ? WHITE : BLACK; }
inline Piece make_piece(Color c, PieceType pt) { return Piece(c * 6 + pt); }

inline PieceType promotion_piece_type(int code) {
    switch (code) {
        case 1: return QUEEN;
        case 2: return ROOK;
        case 3: return BISHOP;
        case 4: return KNIGHT;
        default: return PIECE_TYPE_NB;
    }
}

inline char promotion_to_char(int code) {
    switch (code) {
        case 1: return 'q';
        case 2: return 'r';
        case 3: return 'b';
        case 4: return 'n';
        default: return '\0';
    }
}