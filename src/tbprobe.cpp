#include "tbprobe.h"

#include "../external/Fathom-master/src/tbprobe.h"

#include "movegen.h"

#include <algorithm>
#include <climits>
#include <mutex>

namespace Tablebases {
namespace {

bool g_available = false;
std::mutex g_init_mutex;

unsigned ep_square(const Position& pos) {
    return pos.ep_square() == SQ_NONE ? 0U : unsigned(pos.ep_square());
}

unsigned probe_wdl_raw(const Position& pos) {
    return tb_probe_wdl(pos.pieces(WHITE), pos.pieces(BLACK), pos.pieces(KING),
                        pos.pieces(QUEEN), pos.pieces(ROOK), pos.pieces(BISHOP),
                        pos.pieces(KNIGHT), pos.pieces(PAWN), 0U, 0U, ep_square(pos),
                        pos.side_to_move() == WHITE);
}

unsigned probe_root_raw(const Position& pos) {
    return tb_probe_root(pos.pieces(WHITE), pos.pieces(BLACK), pos.pieces(KING),
                         pos.pieces(QUEEN), pos.pieces(ROOK), pos.pieces(BISHOP),
                         pos.pieces(KNIGHT), pos.pieces(PAWN),
                         unsigned(std::max(0, pos.halfmove_clock())), 0U, ep_square(pos),
                         pos.side_to_move() == WHITE, nullptr);
}

int wdl_to_score(unsigned wdl) {
    switch (wdl) {
        case TB_WIN: return 1;
        case TB_LOSS: return -1;
        case TB_BLESSED_LOSS:
        case TB_DRAW:
        case TB_CURSED_WIN: return 0;
        default: return INT_MIN;
    }
}

Move decode_root_move(const Position& pos, unsigned result) {
    const Square from = int(TB_GET_FROM(result));
    const Square to = int(TB_GET_TO(result));
    const int promotion = int(TB_GET_PROMOTES(result));
    const bool enPassant = TB_GET_EP(result) != 0;

    Position mutablePosition = pos;
    Move legal[MAX_MOVES];
    const int count = MoveGen::generate_legal(mutablePosition, legal);
    for (int i = 0; i < count; ++i) {
        const Move move = legal[i];
        if (move.from() == from && move.to() == to && move.promo() == promotion
            && (move.flags() == FLAG_EN_PASSANT) == enPassant)
            return move;
    }
    return MOVE_NONE;
}

} // namespace

void init(const std::string& path) {
    std::lock_guard<std::mutex> lock(g_init_mutex);
    tb_free();
    g_available = !path.empty() && tb_init(path.c_str()) && TB_LARGEST > 0;
}

bool available() { return g_available; }
int max_cardinality() { return g_available ? int(TB_LARGEST) : 0; }

int probe_wdl(const Position& pos, int& success) {
    success = 0;
    if (!g_available || pos.castling_rights() != 0 || pos.halfmove_clock() != 0
        || unsigned(popcount(pos.occupancy())) > TB_LARGEST)
        return INT_MIN;

    const unsigned result = probe_wdl_raw(pos);
    const int score = wdl_to_score(result);
    success = score != INT_MIN;
    return score;
}

int probe_dtz(const Position& pos, int& success) {
    success = 0;
    if (!g_available || pos.castling_rights() != 0
        || unsigned(popcount(pos.occupancy())) > TB_LARGEST)
        return INT_MIN;

    const unsigned result = probe_root_raw(pos);
    if (result == TB_RESULT_FAILED)
        return INT_MIN;
    success = 1;
    return int(TB_GET_DTZ(result));
}

Move probe_root(const Position& pos, int& score, int& success) {
    score = 0;
    success = 0;
    if (!g_available || pos.castling_rights() != 0
        || unsigned(popcount(pos.occupancy())) > TB_LARGEST)
        return MOVE_NONE;

    const unsigned result = probe_root_raw(pos);
    if (result == TB_RESULT_FAILED)
        return MOVE_NONE;

    const int wdl = wdl_to_score(TB_GET_WDL(result));
    if (wdl == INT_MIN)
        return MOVE_NONE;
    score = wdl;
    success = 1;
    return decode_root_move(pos, result);
}

} // namespace Tablebases
