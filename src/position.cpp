#include "position.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstring>
#include <random>
#include <sstream>
#include <string>

uint64_t zobrist_piece[PIECE_NB][64];
uint64_t zobrist_castling[16];
uint64_t zobrist_ep[8];
uint64_t zobrist_side;

void init_zobrist() {
    static bool initialized = false;
    if (initialized) return;

    std::mt19937_64 rng(0xBACAFE1234567ULL);
    for (int p = 0; p < PIECE_NB; ++p)
        for (int s = 0; s < 64; ++s)
            zobrist_piece[p][s] = rng();
    for (int i = 0; i < 16; ++i)
        zobrist_castling[i] = rng();
    for (int i = 0; i < 8; ++i)
        zobrist_ep[i] = rng();
    zobrist_side = rng();
    initialized = true;
}

Position::Position() {
    init_zobrist();
    set_startpos();
}

void Position::put_piece(Piece piece, Square square) {
    if (square < 0 || square >= 64 || piece < 0 || piece >= PIECE_NB)
        return;
    board[square] = piece;
    by_type[piece_type(piece)] |= square_bb(square);
    by_color[piece_color(piece)] |= square_bb(square);
    if (piece_type(piece) == KING)
        king_sq[piece_color(piece)] = square;
}

void Position::remove_piece(Square square) {
    if (square < 0 || square >= 64)
        return;
    const Piece piece = board[square];
    if (piece == NO_PIECE)
        return;
    by_type[piece_type(piece)] &= ~square_bb(square);
    by_color[piece_color(piece)] &= ~square_bb(square);
    if (piece_type(piece) == KING)
        king_sq[piece_color(piece)] = SQ_NONE;
    board[square] = NO_PIECE;
}

void Position::move_piece(Square from, Square to) {
    if (from < 0 || from >= 64 || to < 0 || to >= 64 || board[from] == NO_PIECE)
        return;
    const Piece piece = board[from];
    remove_piece(from);
    put_piece(piece, to);
}

void Position::set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
}

bool Position::set_fen(const std::string& fen_text) {
    std::istringstream input(fen_text);
    std::string placement, active, castling, ep;
    std::string halfmove_text, fullmove_text, extra;
    if (!(input >> placement >> active >> castling >> ep >> halfmove_text >> fullmove_text)
        || (input >> extra))
        return false;

    int halfmove = 0;
    int fullmove = 0;
    const auto half_result = std::from_chars(
        halfmove_text.data(), halfmove_text.data() + halfmove_text.size(), halfmove);
    const auto full_result = std::from_chars(
        fullmove_text.data(), fullmove_text.data() + fullmove_text.size(), fullmove);
    if (half_result.ec != std::errc{} || half_result.ptr != halfmove_text.data() + halfmove_text.size()
        || full_result.ec != std::errc{} || full_result.ptr != fullmove_text.data() + fullmove_text.size()
        || halfmove < 0 || fullmove < 1)
        return false;

    Piece parsed_board[64];
    std::fill(std::begin(parsed_board), std::end(parsed_board), NO_PIECE);
    int rank = 7;
    int file = 0;
    int white_kings = 0;
    int black_kings = 0;
    int white_pieces = 0;
    int black_pieces = 0;
    int white_pawns = 0;
    int black_pawns = 0;
    for (char c : placement) {
        if (c == '/') {
            if (file != 8 || rank == 0)
                return false;
            --rank;
            file = 0;
            continue;
        }

        if (c >= '1' && c <= '8') {
            file += c - '0';
            if (file > 8)
                return false;
            continue;
        }

        PieceType type;
        switch (static_cast<char>(std::tolower(static_cast<unsigned char>(c)))) {
            case 'p': type = PAWN; break;
            case 'n': type = KNIGHT; break;
            case 'b': type = BISHOP; break;
            case 'r': type = ROOK; break;
            case 'q': type = QUEEN; break;
            case 'k': type = KING; break;
            default: return false;
        }
        if (file >= 8 || rank < 0)
            return false;

        const Color color = std::isupper(static_cast<unsigned char>(c)) ? WHITE : BLACK;
        if (type == PAWN && (rank == 0 || rank == 7))
            return false;
        parsed_board[rank * 8 + file] = make_piece(color, type);
        ++file;
        if (color == WHITE) {
            ++white_pieces;
            if (type == PAWN) ++white_pawns;
        } else {
            ++black_pieces;
            if (type == PAWN) ++black_pawns;
        }
        if (type == KING) {
            if (color == WHITE) ++white_kings;
            else ++black_kings;
        }
    }
    if (rank != 0 || file != 8 || white_kings != 1 || black_kings != 1
        || white_pieces > 16 || black_pieces > 16 || white_pawns > 8 || black_pawns > 8)
        return false;

    if (active != "w" && active != "b")
        return false;
    const Color parsed_side = active == "w" ? WHITE : BLACK;

    int rights = 0;
    if (castling != "-") {
        for (char c : castling) {
            int bit = 0;
            switch (c) {
                case 'K': bit = 1; break;
                case 'Q': bit = 2; break;
                case 'k': bit = 4; break;
                case 'q': bit = 8; break;
                default: return false;
            }
            if (rights & bit)
                return false;
            rights |= bit;
        }
    }

    Square parsed_ep = SQ_NONE;
    if (ep != "-") {
        if (ep.size() != 2 || ep[0] < 'a' || ep[0] > 'h'
            || ep[1] < '1' || ep[1] > '8')
            return false;
        const int ep_rank = ep[1] - '1';
        if ((parsed_side == WHITE && ep_rank != 5)
            || (parsed_side == BLACK && ep_rank != 2))
            return false;
        parsed_ep = Square(ep_rank * 8 + ep[0] - 'a');
        const Square captured_square = Square(parsed_ep + (parsed_side == WHITE ? -8 : 8));
        const Square origin_square = Square(parsed_ep + (parsed_side == WHITE ? 8 : -8));
        if (parsed_board[parsed_ep] != NO_PIECE
            || parsed_board[captured_square] != make_piece(~parsed_side, PAWN)
            || parsed_board[origin_square] != NO_PIECE)
            return false;
    }

    if (fullmove > (MAX_GAME_PLY / 2) + 1)
        return false;

    init_zobrist();
    std::fill(std::begin(board), std::end(board), NO_PIECE);
    std::fill(std::begin(by_type), std::end(by_type), Bitboard(0));
    std::fill(std::begin(by_color), std::end(by_color), Bitboard(0));
    king_sq[WHITE] = king_sq[BLACK] = SQ_NONE;
    for (Square square = 0; square < 64; ++square)
        if (parsed_board[square] != NO_PIECE)
            put_piece(parsed_board[square], square);

    stm = parsed_side;
    gamePly = (fullmove - 1) * 2 + (stm == BLACK ? 1 : 0);
    std::fill(std::begin(stateStack), std::end(stateStack), StateInfo{});
    stateIndex = 0;
    StateInfo& state = stateStack[stateIndex];
    state.castling_rights = rights;
    state.ep_square = parsed_ep;
    state.halfmove_clock = halfmove;
    state.captured = NO_PIECE;

    uint64_t key = 0;
    for (Square square = 0; square < 64; ++square)
        if (board[square] != NO_PIECE)
            key ^= zobrist_piece[board[square]][square];
    key ^= zobrist_castling[state.castling_rights];
    if (state.ep_square != SQ_NONE)
        key ^= zobrist_ep[state.ep_square % 8];
    if (stm == BLACK)
        key ^= zobrist_side;
    state.key = key;
    state.checkers = attackers_to(king_sq[stm], occupancy()) & by_color[~stm];
    return true;
}

std::string Position::fen() const {
    std::ostringstream output;
    for (int rank = 7; rank >= 0; --rank) {
        int empty = 0;
        for (int file = 0; file < 8; ++file) {
            const Square square = Square(rank * 8 + file);
            const Piece piece = board[square];
            if (piece == NO_PIECE) {
                ++empty;
                continue;
            }
            if (empty) {
                output << empty;
                empty = 0;
            }
            const char symbols[] = "PNBRQKpnbrqk";
            output << symbols[piece];
        }
        if (empty)
            output << empty;
        if (rank)
            output << '/';
    }

    const StateInfo& state = stateStack[stateIndex];
    output << ' ' << (stm == WHITE ? 'w' : 'b') << ' ';
    if (!state.castling_rights)
        output << '-';
    else {
        if (state.castling_rights & 1) output << 'K';
        if (state.castling_rights & 2) output << 'Q';
        if (state.castling_rights & 4) output << 'k';
        if (state.castling_rights & 8) output << 'q';
    }
    output << ' ';
    if (state.ep_square == SQ_NONE)
        output << '-';
    else
        output << char('a' + state.ep_square % 8) << char('1' + state.ep_square / 8);
    output << ' ' << state.halfmove_clock << ' ' << (1 + gamePly / 2);
    return output.str();
}

Bitboard Position::attackers_to(Square square, Bitboard occupied) const {
    return (Bitboards::PawnAttacks[BLACK][square] & pieces(PAWN, WHITE))
         | (Bitboards::PawnAttacks[WHITE][square] & pieces(PAWN, BLACK))
         | (Bitboards::KnightAttacks[square] & pieces(KNIGHT))
         | (Bitboards::KingAttacks[square] & pieces(KING))
         | (bishop_attacks(square, occupied) & (pieces(BISHOP) | pieces(QUEEN)))
         | (rook_attacks(square, occupied) & (pieces(ROOK) | pieces(QUEEN)));
}

Bitboard Position::attacks_from(PieceType type, Square square, Bitboard occupied) const {
    switch (type) {
        case PAWN:   return Bitboards::PawnAttacks[stm][square];
        case KNIGHT: return Bitboards::KnightAttacks[square];
        case BISHOP: return bishop_attacks(square, occupied);
        case ROOK:   return rook_attacks(square, occupied);
        case QUEEN:  return queen_attacks(square, occupied);
        case KING:   return Bitboards::KingAttacks[square];
        default:     return 0;
    }
}

bool Position::is_attacked(Square square, Color by) const {
    if (square < 0 || square >= 64)
        return false;
    if (Bitboards::PawnAttacks[~by][square] & pieces(PAWN, by)) return true;
    if (Bitboards::KnightAttacks[square] & pieces(KNIGHT, by)) return true;
    if (Bitboards::KingAttacks[square] & pieces(KING, by)) return true;
    const Bitboard occupied = occupancy();
    if (bishop_attacks(square, occupied) & (pieces(BISHOP, by) | pieces(QUEEN, by))) return true;
    if (rook_attacks(square, occupied) & (pieces(ROOK, by) | pieces(QUEEN, by))) return true;
    return false;
}

Bitboard Position::checkers() const {
    return stateStack[stateIndex].checkers;
}

bool Position::legal(Move move) {
    if (stateIndex >= MAX_GAME_PLY || move.from() >= 64 || move.to() >= 64)
        return false;
    const Color us = stm;
    const Piece moving = board[move.from()];
    if (moving == NO_PIECE || piece_color(moving) != us)
        return false;

    if (move.flags() == FLAG_CASTLE) {
        const bool valid_castle = us == WHITE
            ? (move.from() == SQ_E1 && (move.to() == SQ_G1 || move.to() == SQ_C1))
            : (move.from() == SQ_E8 && (move.to() == SQ_G8 || move.to() == SQ_C8));
        if (!valid_castle || piece_type(moving) != KING || is_attacked(move.from(), ~us))
            return false;
        const bool kingside = move.to() > move.from();
        const Square transit = Square(move.from() + (kingside ? 1 : -1));
        const Square rook_square = Square(move.from() + (kingside ? 3 : -4));
        if (board[rook_square] != make_piece(us, ROOK)
            || is_attacked(transit, ~us))
            return false;
    }

    make_move(move);
    const bool result = !is_attacked(king_sq[us], stm);
    unmake_move(move);
    return result;
}

bool Position::gives_check(Move move) {
    if (stateIndex >= MAX_GAME_PLY)
        return false;
    make_move(move);
    const bool result = in_check();
    unmake_move(move);
    return result;
}

void Position::make_move(Move move) {
    if (stateIndex >= MAX_GAME_PLY || move.from() >= 64 || move.to() >= 64)
        return;

    const Square from = move.from();
    const Square to = move.to();
    const Color us = stm;
    const Piece moving = board[from];
    if (moving == NO_PIECE || piece_color(moving) != us
        || (board[to] != NO_PIECE && piece_color(board[to]) == us))
        return;

    const StateInfo previous = stateStack[stateIndex];
    stateStack[stateIndex + 1] = previous;
    StateInfo& current = stateStack[++stateIndex];
    current.ep_square = SQ_NONE;
    current.captured = NO_PIECE;
    current.null_move = false;
    current.move = move;
    current.halfmove_clock = previous.halfmove_clock + 1;
    uint64_t key = previous.key;

    if (previous.ep_square != SQ_NONE)
        key ^= zobrist_ep[previous.ep_square % 8];

    Square capture_square = to;
    if (move.flags() == FLAG_EN_PASSANT)
        capture_square = Square(to + (us == WHITE ? -8 : 8));
    const Piece captured = board[capture_square];
    if (captured != NO_PIECE) {
        remove_piece(capture_square);
        key ^= zobrist_piece[captured][capture_square];
        current.halfmove_clock = 0;
        current.captured = captured;
    }
    if (piece_type(moving) == PAWN)
        current.halfmove_clock = 0;

    move_piece(from, to);
    key ^= zobrist_piece[moving][from] ^ zobrist_piece[moving][to];

    if (move.promo()) {
        const PieceType promoted_type = promotion_piece_type(move.promo());
        if (promoted_type != PIECE_TYPE_NB) {
            const Piece promoted = make_piece(us, promoted_type);
            remove_piece(to);
            put_piece(promoted, to);
            key ^= zobrist_piece[moving][to] ^ zobrist_piece[promoted][to];
        }
    }

    if (move.flags() == FLAG_CASTLE) {
        const bool kingside = to > from;
        const Square rook_from = Square(from + (kingside ? 3 : -4));
        const Square rook_to = Square(from + (kingside ? 1 : -1));
        const Piece rook = board[rook_from];
        if (rook == make_piece(us, ROOK)) {
            move_piece(rook_from, rook_to);
            key ^= zobrist_piece[rook][rook_from] ^ zobrist_piece[rook][rook_to];
        }
    }

    if (move.flags() == FLAG_DOUBLE_PAWN && piece_type(moving) == PAWN) {
        current.ep_square = Square((from + to) / 2);
        key ^= zobrist_ep[current.ep_square % 8];
    }

    static constexpr int castle_mask[64] = {
        13,15,15,15,12,15,15,14,
        15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,
         7,15,15,15, 3,15,15,11
    };
    key ^= zobrist_castling[current.castling_rights];
    current.castling_rights &= castle_mask[from] & castle_mask[to];
    key ^= zobrist_castling[current.castling_rights];

    key ^= zobrist_side;
    current.key = key;
    stm = ~stm;
    ++gamePly;
    current.checkers = attackers_to(king_sq[stm], occupancy()) & by_color[~stm];
}

void Position::unmake_move(Move move) {
    if (stateIndex <= 0 || move.from() >= 64 || move.to() >= 64)
        return;

    const Square from = move.from();
    const Square to = move.to();
    const Color us = ~stm;
    const Piece captured = stateStack[stateIndex].captured;

    stm = us;
    --gamePly;

    if (move.promo()) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), to);
    }
    move_piece(to, from);

    if (move.flags() == FLAG_CASTLE) {
        const bool kingside = to > from;
        const Square rook_from = Square(from + (kingside ? 3 : -4));
        const Square rook_to = Square(from + (kingside ? 1 : -1));
        if (board[rook_to] == make_piece(us, ROOK))
            move_piece(rook_to, rook_from);
    }

    if (captured != NO_PIECE) {
        const Square capture_square = move.flags() == FLAG_EN_PASSANT
            ? Square(to + (us == WHITE ? -8 : 8)) : to;
        put_piece(captured, capture_square);
    }
    --stateIndex;
}

void Position::make_null_move() {
    if (stateIndex >= MAX_GAME_PLY)
        return;
    const StateInfo previous = stateStack[stateIndex];
    stateStack[stateIndex + 1] = previous;
    StateInfo& current = stateStack[++stateIndex];
    current.ep_square = SQ_NONE;
    current.captured = NO_PIECE;
    current.null_move = true;
    current.move = MOVE_NONE;
    uint64_t key = previous.key;
    if (previous.ep_square != SQ_NONE)
        key ^= zobrist_ep[previous.ep_square % 8];
    key ^= zobrist_side;
    current.key = key;
    stm = ~stm;
    current.checkers = attackers_to(king_sq[stm], occupancy()) & by_color[~stm];
}

void Position::unmake_null_move() {
    if (stateIndex <= 0 || !stateStack[stateIndex].null_move)
        return;
    stm = ~stm;
    --stateIndex;
}

bool Position::is_draw() const {
    const StateInfo& current = stateStack[stateIndex];
    if (current.halfmove_clock >= 100)
        return true;

    const int reversible_plies = std::min(current.halfmove_clock, stateIndex);
    for (int distance = 1; distance <= reversible_plies; ++distance) {
        if (stateStack[stateIndex - distance + 1].null_move)
            break;
        if (distance >= 2 && distance % 2 == 0
            && stateStack[stateIndex - distance].key == current.key)
            return true;
    }

    if (pieces(PAWN) || pieces(ROOK) || pieces(QUEEN))
        return false;
    const Bitboard knights = pieces(KNIGHT);
    const Bitboard bishops = pieces(BISHOP);
    const int minor_count = popcount(knights | bishops);
    if (minor_count <= 1)
        return true;
    if (knights)
        return false;

    int bishop_color = -1;
    Bitboard remaining = bishops;
    while (remaining) {
        const Square square = pop_lsb(remaining);
        const int color = ((square / 8) + (square % 8)) & 1;
        if (bishop_color != -1 && color != bishop_color)
            return false;
        bishop_color = color;
    }
    return true;
}
