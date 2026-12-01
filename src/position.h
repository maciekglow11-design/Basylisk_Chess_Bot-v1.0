#pragma once
#include "types.h"
#include "bitboard.h"
#include <string>
#include <array>

struct StateInfo {
    uint64_t key = 0;
    int castling_rights = 0;
    Square ep_square = SQ_NONE;
    int halfmove_clock = 0;
    Piece captured = NO_PIECE;
    Bitboard checkers = 0;
    bool null_move = false;
    Move move = MOVE_NONE;
};

class Position {
public:
    Position();
    void set_startpos();
    bool set_fen(const std::string& fen);
    std::string fen() const;

    Color side_to_move() const { return stm; }
    Bitboard pieces(PieceType pt) const { return by_type[pt]; }
    Bitboard pieces(PieceType pt, Color c) const { return by_type[pt] & by_color[c]; }
    Bitboard pieces(Color c) const { return by_color[c]; }
    Piece piece_on(Square s) const { return board[s]; }
    Square king_square(Color c) const { return king_sq[c]; }
    Bitboard occupancy() const { return by_color[WHITE] | by_color[BLACK]; }

    bool is_attacked(Square s, Color by) const;
    bool in_check() const { return checkers() != 0; }
    Bitboard checkers() const;
    Bitboard attackers_to(Square s, Bitboard occ) const;
    Bitboard attacks_from(PieceType pt, Square s, Bitboard occ) const;

    bool legal(Move m);
    bool gives_check(Move m);

    void make_move(Move m);
    void unmake_move(Move m);
    void make_null_move();
    void unmake_null_move();

    uint64_t key() const { return stateStack[stateIndex].key; }
    int castling_rights() const { return stateStack[stateIndex].castling_rights; }
    Square ep_square() const { return stateStack[stateIndex].ep_square; }
    int halfmove_clock() const { return stateStack[stateIndex].halfmove_clock; }
    int game_ply() const { return gamePly; }
    bool is_draw() const;

    // Stan ścieżki posunięć – potrzebny evaluatorowi NNUE do aktualizacji
    // inkrementalnych (indeks, klucz i ruch, który doprowadził do pozycji).
    int state_index() const { return stateIndex; }
    uint64_t key_at(int index) const { return stateStack[index].key; }
    Move move_played() const { return stateStack[stateIndex].move; }
    Piece captured() const { return stateStack[stateIndex].captured; }
    bool last_was_null() const { return stateStack[stateIndex].null_move; }

private:
    Piece board[64];
    Bitboard by_type[PIECE_TYPE_NB];
    Bitboard by_color[COLOR_NB];
    Square king_sq[COLOR_NB];
    Color stm;
    int gamePly;

    StateInfo stateStack[MAX_GAME_PLY + 1]{};
    int stateIndex = 0;

    void put_piece(Piece p, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
};

// Zobrist – zadeklarowane, zdefiniowane w position.cpp
extern uint64_t zobrist_piece[PIECE_NB][64];
extern uint64_t zobrist_castling[16];
extern uint64_t zobrist_ep[8];
extern uint64_t zobrist_side;
void init_zobrist();
