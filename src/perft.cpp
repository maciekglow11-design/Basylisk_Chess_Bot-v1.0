// perft.cpp
#include "perft.h"
#include "book.h"
#include "eval.h"
#include "movegen.h"
#include "search.h"
#include "uci.h"

#include <iostream>
#include <stdexcept>

uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    if (depth < 0) return 0;
    Move moves[MAX_MOVES];
    int n = MoveGen::generate_legal(pos, moves);
    if (depth == 1) return n;
    uint64_t nodes = 0;
    for (int i = 0; i < n; ++i) {
        pos.make_move(moves[i]);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(moves[i]);
    }
    return nodes;
}

void run_perft_suite() {
    struct Test { const char* fen; int depth; uint64_t expected; };
    const Test tests[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL},
    };

    std::cout << "Running perft suite...\n";
    Position initial_position;
    initial_position.set_startpos();
    if (Book::key(initial_position) != 0x463B96181691FC9CULL)
        throw std::runtime_error("Polyglot key does not match the standard start position");

    for (const auto& t : tests) {

        Position pos;
        if (!pos.set_fen(t.fen))
            throw std::runtime_error("Invalid FEN in perft test");
        const std::string initial_fen = pos.fen();
        const uint64_t initial_key = pos.key();
        uint64_t got = perft(pos, t.depth);
        std::cout << "depth " << t.depth << ": " << got
                  << (got == t.expected ? " OK" : " FAIL (expected " + std::to_string(t.expected) + ")")
                  << "\n";
        if (got != t.expected)
            throw std::runtime_error("Perft mismatch");
        if (pos.fen() != initial_fen || pos.key() != initial_key)
            throw std::runtime_error("Position was not restored after perft");
    }

    Position parsed;
    if (!UCI::handle_position("position startpos moves e2e4 d7d5 e4d5", parsed))
        throw std::runtime_error("UCI move parsing failed");
    if (parsed.side_to_move() != BLACK || parsed.piece_on(SQ_D5) != W_PAWN)
        throw std::runtime_error("UCI move application failed");
    const std::string before_invalid_fen = parsed.fen();
    if (UCI::handle_position("position startpos moves e2e5", parsed)
        || parsed.fen() != before_invalid_fen)
        throw std::runtime_error("Invalid UCI position was not rejected safely");

    const Move castle_encoding(SQ_E1, SQ_G1, 0, FLAG_CASTLE);
    const Move double_encoding(SQ_E2, SQ_E4, 0, FLAG_DOUBLE_PAWN);
    if (castle_encoding.flags() != FLAG_CASTLE || double_encoding.flags() != FLAG_DOUBLE_PAWN)
        throw std::runtime_error("Move flags do not round-trip");

    Position with_castling_rights;
    Position without_castling_rights;
    if (!with_castling_rights.set_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1")
        || !without_castling_rights.set_fen(
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1")
        || Eval::evaluate(with_castling_rights) - Eval::evaluate(without_castling_rights) != 40)
        throw std::runtime_error("Castling rights evaluation bonus was not applied");

    Position with_safe_castling;
    Position without_safe_castling;
    if (!with_safe_castling.set_fen(
            "rnbqk2r/pppppppp/5n2/2b5/2B5/5N2/PPPPPPPP/RNBQK2R w KQ - 0 1")
        || !without_safe_castling.set_fen(
            "rnbqk2r/pppppppp/5n2/2b5/2B5/5N2/PPPPPPPP/RNBQK2R w - - 0 1")
        || Eval::evaluate(with_safe_castling) - Eval::evaluate(without_safe_castling) != 60)
        throw std::runtime_error("Safe castling setup evaluation bonus was not applied");

    auto has_castle = [](Position& pos, Square from, Square to) {
        Move legal[MAX_MOVES];
        const int count = MoveGen::generate_legal(pos, legal);
        for (int i = 0; i < count; ++i)
            if (legal[i].flags() == FLAG_CASTLE
                && legal[i].from() == from && legal[i].to() == to)
                return true;
        return false;
    };

    Position castle_position;
    if (!castle_position.set_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"))
        throw std::runtime_error("Could not create castling test position");
    const std::string castle_fen = castle_position.fen();
    const uint64_t castle_key = castle_position.key();
    if (!has_castle(castle_position, SQ_E1, SQ_G1)
        || !has_castle(castle_position, SQ_E1, SQ_C1))
        throw std::runtime_error("Legal white castling move was not generated");
    const Move white_castle(SQ_E1, SQ_G1, 0, FLAG_CASTLE);
    castle_position.make_move(white_castle);
    if (castle_position.piece_on(SQ_G1) != make_piece(WHITE, KING)
        || castle_position.piece_on(SQ_F1) != make_piece(WHITE, ROOK)
        || (castle_position.castling_rights() & 3) != 0)
        throw std::runtime_error("White castling did not update king, rook, and rights");
    castle_position.unmake_move(white_castle);
    if (castle_position.fen() != castle_fen || castle_position.key() != castle_key)
        throw std::runtime_error("White castling did not restore the position");

    Position black_castle_position;
    if (!black_castle_position.set_fen("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")
        || !has_castle(black_castle_position, SQ_E8, SQ_G8)
        || !has_castle(black_castle_position, SQ_E8, SQ_C8))
        throw std::runtime_error("Legal black castling move was not generated");

    Position attacked_castle_position;
    if (!attacked_castle_position.set_fen("r3k2r/8/8/8/8/5r2/8/R3K2R w KQkq - 0 1")
        || has_castle(attacked_castle_position, SQ_E1, SQ_G1))
        throw std::runtime_error("Castling through an attacked square was allowed");

    Search terminal_search;
    Position search_start;
    search_start.set_startpos();
    SearchLimits one_ply;
    one_ply.depth = 1;
    terminal_search.go(search_start, one_ply);
    if (!terminal_search.best_move())
        throw std::runtime_error("Search did not return a move in the starting position");

    for (const char* fen : {
             "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
             "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
         }) {
        Position terminal;
        if (!terminal.set_fen(fen))
            throw std::runtime_error("Could not create terminal search test position");
        Move legal[MAX_MOVES];
        if (MoveGen::generate_legal(terminal, legal) != 0)
            throw std::runtime_error("Terminal search test position has legal moves");
        terminal_search.go(terminal, SearchLimits{});
        if (terminal_search.best_move())
            throw std::runtime_error("Search returned a stale move from a previous position");
    }

    std::cout << "All perft tests passed.\n";
}
