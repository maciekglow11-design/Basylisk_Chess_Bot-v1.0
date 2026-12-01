#include "search.h"

#include "book.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

// Konfiguracja tablic końcówek Syzygy (ustawiana przez opcje UCI).
int TBCardinality = 0;   // maksymalna liczba bierek dla probe (0 = wyłączone)
bool TBUseRoot = true;   // probe DTZ w korzeniu wyszukiwania

namespace {

constexpr int VALUE_MATE = 30000;
constexpr int VALUE_INFINITE = 30001;
constexpr int VALUE_NONE = 30002;
constexpr int MAX_PLY_SEARCH = MAX_PLY - 2;

enum Bound { BOUND_NONE = 0, BOUND_EXACT = 1, BOUND_LOWER = 2, BOUND_UPPER = 3 };

constexpr int SeeValue[PIECE_TYPE_NB] = { 100, 320, 330, 500, 900, 20000 };

int LMR[MAX_PLY + 1][64];

// Konfiguracja tablic końcówek Syzygy (ustawiana przez opcje UCI).

int value_to_tt(int value, int ply) {
    if (value >= VALUE_MATE - MAX_PLY) return value + ply;
    if (value <= -VALUE_MATE + MAX_PLY) return value - ply;
    return value;
}

int value_from_tt(int value, int ply) {
    if (value >= VALUE_MATE - MAX_PLY) return value - ply;
    if (value <= -VALUE_MATE + MAX_PLY) return value + ply;
    return value;
}

std::string move_to_uci(Move move) {
    if (!move) return {};
    std::string result;
    result += char('a' + move.from() % 8);
    result += char('1' + move.from() / 8);
    result += char('a' + move.to() % 8);
    result += char('1' + move.to() / 8);
    const char promotion = promotion_to_char(move.promo());
    if (promotion) result += promotion;
    return result;
}

// Statyczna ocena wymiany (SEE) na polu docelowym: czy ruch osiąga co najmniej
// zadany zysk materialny, zakładając, że obie strony biją najmniej wartościową
// bierką i przestają, gdy wymiana przestaje się opłacać.
bool see_ge(const Position& pos, Move move, int threshold) {
    if (move.flags() == FLAG_CASTLE)
        return 0 >= threshold;

    const Square from = move.from();
    const Square to = move.to();
    const Color us = pos.side_to_move();

    const Piece victim = move.flags() == FLAG_EN_PASSANT ? make_piece(~us, PAWN)
                                                        : pos.piece_on(to);
    int swap = (victim == NO_PIECE ? 0 : SeeValue[piece_type(victim)]) - threshold;
    if (swap < 0)
        return false;

    Piece attacker = pos.piece_on(from);
    if (move.promo())
        attacker = make_piece(us, promotion_piece_type(move.promo()));
    swap = SeeValue[piece_type(attacker)] - swap;
    if (swap <= 0)
        return true;

    Bitboard occupied = pos.occupancy() ^ square_bb(from) ^ square_bb(to);
    if (move.flags() == FLAG_EN_PASSANT)
        occupied ^= square_bb(Square(to + (us == WHITE ? -8 : 8)));

    Bitboard attackers = pos.attackers_to(to, occupied) & occupied;
    Color stm = us;
    int result = 1;

    while (true) {
        stm = ~stm;
        attackers &= occupied;
        const Bitboard stmAttackers = attackers & pos.pieces(stm);
        if (!stmAttackers)
            break;

        PieceType pieceType = PAWN;
        while (pieceType < KING && !(stmAttackers & pos.pieces(pieceType)))
            pieceType = PieceType(pieceType + 1);

        if (pieceType == KING) {
            if (!(attackers & pos.pieces(~stm) & occupied))
                result ^= 1;
            break;
        }

        result ^= 1;
        swap = SeeValue[pieceType] - swap;
        if (swap < result)
            break;

        occupied ^= square_bb(lsb(stmAttackers & pos.pieces(pieceType)));
        attackers |= (rook_attacks(to, occupied) & (pos.pieces(ROOK) | pos.pieces(QUEEN)))
                   | (bishop_attacks(to, occupied) & (pos.pieces(BISHOP) | pos.pieces(QUEEN)));
    }
    return bool(result);
}

} // namespace

void Search::History::clear() {
    *this = History{};
}

void Search::init() {
    Eval::init();
    if (TT.empty())
        TT.resize(256);

    static bool tablesReady = false;
    if (!tablesReady) {
        for (int depth = 1; depth <= MAX_PLY; ++depth)
            for (int move = 1; move < 64; ++move)
                LMR[depth][move] = int(0.75
                    + std::log(double(depth)) * std::log(double(move)) / 2.25);
        tablesReady = true;
    }

    if (!history)
        history = std::make_unique<History>();
    history->clear();
}

void Search::clear() {
    if (history)
        history->clear();
    TT.new_search();
}

void Search::stop() {
    if (shared) {
        shared->stop.store(true, std::memory_order_relaxed);
        shared->ponderCondition.notify_all();
    }
}

void Search::ponderhit() {
    if (!shared || !shared->pondering.exchange(false, std::memory_order_relaxed))
        return;
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    shared->startMs.store(now, std::memory_order_relaxed);
    shared->ponderCondition.notify_all();
}

int Search::elapsed_ms() const {
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return int(now - shared->startMs.load(std::memory_order_relaxed));
}


bool Search::should_stop() {
    if (shared->stop.load(std::memory_order_relaxed))
        return true;
    if (shared->nodeLimit
        && shared->nodes.load(std::memory_order_relaxed) >= shared->nodeLimit) {
        shared->stop.store(true, std::memory_order_relaxed);
        return true;
    }
    if (!silent && shared->useTimeLimit.load(std::memory_order_relaxed)
        && !shared->pondering.load(std::memory_order_relaxed)) {
        const uint64_t nodes = shared->nodes.load(std::memory_order_relaxed);
        if ((nodes & 1023U) == 0
            && elapsed_ms() >= shared->hardLimitMs.load(std::memory_order_relaxed)) {
            shared->stop.store(true, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}


int Search::time_for_move(const SearchLimits& limits, Color stm) const {
    const int remaining = stm == WHITE ? limits.wtime : limits.btime;
    const int increment = stm == WHITE ? limits.winc : limits.binc;
    if (remaining <= 0)
        return 0;

    const int moves_to_go = limits.movestogo > 0 ? std::min(limits.movestogo, 40) : 30;
    const int allocation = remaining / moves_to_go + increment * 3 / 4;
    const int reserve = std::min(remaining / 20, 40 + increment / 2);
    return std::max(1, std::min(allocation, remaining - reserve));
}

// Probe Syzygy podczas przeszukiwania. Zwraca wynik WDL w skali silnika
// albo VALUE_NONE, gdy pozycji nie ma w tablicach.
int Search::probe_tablebases(const Position& pos, int ply) {
    if (TBCardinality <= 0 || !Tablebases::available())
        return VALUE_NONE;
    if (pos.castling_rights() != 0)
        return VALUE_NONE;
    if (popcount(pos.occupancy()) > TBCardinality)
        return VALUE_NONE;

    int success = 0;
    const int wdl = Tablebases::probe_wdl(pos, success);
    if (!success)
        return VALUE_NONE;
    // Wynik: wygrana +2 pionki, remis 0, porażka -2 pionki (od strony na posunięciu),
    // skorygowany o głębokość, żeby silnik preferował szybsze wygrane.
    if (wdl > 0) return VALUE_MATE - MAX_PLY - 1 - ply;
    if (wdl < 0) return -(VALUE_MATE - MAX_PLY - 1 - ply);
    return 0;
}

void Search::publish(Move move, int depth) {
    if (!move)
        return;
    uint64_t current = shared->bestResult.load(std::memory_order_relaxed);
    const uint64_t candidate = (uint64_t(uint32_t(depth)) << 32) | move.data;
    while (depth > int(current >> 32)) {
        if (shared->bestResult.compare_exchange_weak(current, candidate,
                                                     std::memory_order_relaxed))
            return;
    }
}


void Search::update_history(int16_t& entry, int bonus) const {
    bonus = std::clamp(bonus, -1200, 1200);
    entry = int16_t(entry + bonus - entry * std::abs(bonus) / 16384);
}

int Search::history_value(const Position& pos, Move move, Stack* ss) const {
    const Piece piece = pos.piece_on(move.from());
    int value = history->butterfly[pos.side_to_move()][move.from()][move.to()];
    if (ss->movedPiece != NO_PIECE && ss->currentMove && ss->currentMove != MOVE_NULL)
        value += history->continuation[ss->movedPiece][ss->currentMove.to()][piece][move.to()];
    return value;
}

// Statystyka zbić: która bierka bije na jakim polu jakiego rodzaju bierkę.
int Search::capture_history(const Position& pos, Move move) const {
    const Piece attacker = pos.piece_on(move.from());
    const Piece victim = move.flags() == FLAG_EN_PASSANT
        ? make_piece(~pos.side_to_move(), PAWN) : pos.piece_on(move.to());
    const int victimType = victim == NO_PIECE ? PIECE_TYPE_NB : piece_type(victim);
    return history->capture[attacker][move.to()][victimType];
}

void Search::score_moves(const Position& pos, ScoredMove* list, int count, Move ttMove,
                         Stack* ss) const {
    const Color us = pos.side_to_move();
    for (int i = 0; i < count; ++i) {
        const Move move = list[i].move;
        list[i].seeValue = 0;
        if (move == ttMove) {
            list[i].score = 1'000'000'000;
            continue;
        }

        const bool enPassant = move.flags() == FLAG_EN_PASSANT;
        const Piece victim = enPassant ? make_piece(~us, PAWN) : pos.piece_on(move.to());
        if (victim != NO_PIECE || move.promo()) {
            int value = victim == NO_PIECE ? 0 : SeeValue[piece_type(victim)];
            if (move.promo())
                value += SeeValue[promotion_piece_type(move.promo())];
            list[i].seeValue = see_ge(pos, move, 0) ? 1 : -1;
            const int attacker = SeeValue[piece_type(pos.piece_on(move.from()))];
            const int base = value * 1000 - attacker + capture_history(pos, move) / 4;
            list[i].score = list[i].seeValue >= 0 ? 500'000'000 + base : -100'000'000 + base;
            continue;
        }

        if (move == ss->killers[0]) {
            list[i].score = 300'000'000;
            continue;
        }
        if (move == ss->killers[1]) {
            list[i].score = 299'000'000;
            continue;
        }
        const Piece piece = pos.piece_on(move.from());
        if (ss->movedPiece != NO_PIECE && ss->currentMove && ss->currentMove != MOVE_NULL
            && move == history->counter[ss->movedPiece][ss->currentMove.to()]) {
            list[i].score = 298'000'000;
            continue;
        }
        list[i].score = 100'000'000 + history_value(pos, move, ss)
                      + (piece == make_piece(us, PAWN) ? 0 : 0);
    }
}

void Search::update_stats(const Position& pos, Move bestMove, int depth, Stack* ss,
                          ScoredMove* list, int tried) {
    const Color us = pos.side_to_move();
    const int bonus = std::min(16 * depth * depth + 32 * depth, 1200);

    // Zbicie trafia do statystyki zbić i nie jest "cichym" posunięciem, więc nie
    // trafia do tablic killerów ani historii posunięć cichych.
    const Piece victim = bestMove.flags() == FLAG_EN_PASSANT
        ? make_piece(~us, PAWN) : pos.piece_on(bestMove.to());
    if (victim != NO_PIECE || bestMove.promo()) {
        const Piece attacker = pos.piece_on(bestMove.from());
        const int victimType = victim == NO_PIECE ? PIECE_TYPE_NB : piece_type(victim);
        update_history(history->capture[attacker][bestMove.to()][victimType], bonus);
        return;
    }

    if (ss->killers[0] != bestMove) {
        ss->killers[1] = ss->killers[0];
        ss->killers[0] = bestMove;
    }

    const Piece piece = pos.piece_on(bestMove.from());
    if (ss->movedPiece != NO_PIECE && ss->currentMove && ss->currentMove != MOVE_NULL)
        history->counter[ss->movedPiece][ss->currentMove.to()] = bestMove;

    update_history(history->butterfly[us][bestMove.from()][bestMove.to()], bonus);
    if (ss->movedPiece != NO_PIECE && ss->currentMove && ss->currentMove != MOVE_NULL)
        update_history(history->continuation[ss->movedPiece][ss->currentMove.to()][piece]
                                               [bestMove.to()], bonus);

    for (int i = 0; i < tried; ++i) {
        const Move move = list[i].move;
        if (move == bestMove)
            continue;
        if (pos.piece_on(move.to()) != NO_PIECE || move.promo()
            || move.flags() == FLAG_EN_PASSANT)
            continue;
        update_history(history->butterfly[us][move.from()][move.to()], -bonus);
        if (ss->movedPiece != NO_PIECE && ss->currentMove && ss->currentMove != MOVE_NULL)
            update_history(history->continuation[ss->movedPiece][ss->currentMove.to()]
                                                    [pos.piece_on(move.from())][move.to()], -bonus);
    }
}

int Search::negamax(Position& pos, int depth, int alpha, int beta, int ply, bool cutNode,
                    Stack* ss) {
    const bool pvNode = beta - alpha > 1;
    const bool rootNode = ply == 0;

    if (depth <= 0)
        return qsearch(pos, alpha, beta, ply, ss);
    if (should_stop())
        return 0;
    if (ply > seldepth)
        seldepth = ply;

    shared->nodes.fetch_add(1, std::memory_order_relaxed);

    ss->pvLen = 0;

    if (ply >= MAX_PLY_SEARCH)
        return Eval::evaluate(pos);
    if (!rootNode && pos.is_draw())
        return 0;

    const bool inCheck = pos.in_check();
    ss->inCheck = inCheck;

    // Syzygy ma sens tylko wtedy, gdy pozycja nie jest szachem.
    if (!rootNode && !inCheck) {
        const int tbScore = probe_tablebases(pos, ply);
        if (tbScore != VALUE_NONE) return tbScore;
    }


    alpha = std::max(alpha, -VALUE_MATE + ply);
    beta = std::min(beta, VALUE_MATE - ply - 1);
    if (alpha >= beta)
        return alpha;

    if (inCheck && depth < 8)
        ++depth;

    bool ttHit = false;
    const TTEntry tte = TT.probe(pos.key(), ttHit);
    Move ttMove = ttHit ? Move(tte.move) : MOVE_NONE;
    if (ttMove && (ttMove.from() >= 64 || ttMove.to() >= 64))
        ttMove = MOVE_NONE;

    const int ttValue = ttHit ? value_from_tt(tte.value, ply) : VALUE_NONE;
    const int ttBound = ttHit ? int(tte.bound) : int(BOUND_NONE);

    const int ttDepth = ttHit ? tte.depth : 0;

    if (!pvNode && ttHit && ttDepth >= depth
        && (ttBound == BOUND_EXACT || (ttBound == BOUND_LOWER && ttValue >= beta)
            || (ttBound == BOUND_UPPER && ttValue <= alpha)))
        return ttValue;

    int staticEval;
    if (inCheck)
        staticEval = VALUE_NONE;
    else if (ttHit && tte.eval != VALUE_NONE)
        staticEval = tte.eval;
    else
        staticEval = Eval::evaluate(pos);
    ss->staticEval = staticEval;

    const bool improving = !inCheck && ply >= 2 && ss[-2].staticEval != VALUE_NONE
                        && staticEval > ss[-2].staticEval;

    if (!pvNode && !inCheck && std::abs(beta) < VALUE_MATE - MAX_PLY) {
        // Odwrotne przycinanie jałowe.
        if (depth <= 8 && staticEval - (75 + 60 * depth) + (improving ? 45 : 0) >= beta)
            return staticEval;

        // Posunięcie puste. Zugzwang grozi tylko wtedy, gdy strona na posunięciu
        // nie ma figur poza pionkami – liczy się jej materiał, nie przeciwnika.
        const Color stm = pos.side_to_move();
        if (depth >= 3 && staticEval >= beta && pos.halfmove_clock() < 90
            && (pos.pieces(KNIGHT, stm) | pos.pieces(BISHOP, stm) | pos.pieces(ROOK, stm)
                | pos.pieces(QUEEN, stm))) {
            const int reduction = 4 + depth / 4 + std::min(3, (staticEval - beta) / 180);
            ss->currentMove = MOVE_NULL;
            ss->movedPiece = NO_PIECE;
            pos.make_null_move();
            const int value = -negamax(pos, depth - reduction - 1, -beta, -beta + 1, ply + 1,
                                       !cutNode, ss + 1);
            pos.unmake_null_move();
            if (should_stop())
                return 0;
            if (value >= beta)
                return value >= VALUE_MATE - MAX_PLY ? beta : value;
        }
    }

    // Razoring.
    if (!pvNode && !inCheck && depth <= 3 && staticEval + 260 * depth < alpha) {
        const int value = qsearch(pos, alpha, beta, ply, ss);
        if (value <= alpha)
            return value;
    }

    // Redukcja iteracyjna przy braku ruchu z tablicy transpozycji.
    if (depth >= 4 && !ttMove && !inCheck)
        --depth;

    Move* pseudo = ss->pseudoMoves;
    ScoredMove* list = ss->scoredMoves;
    const int count = MoveGen::generate_pseudo(pos, pseudo);
    for (int i = 0; i < count; ++i)
        list[i].move = pseudo[i];
    score_moves(pos, list, count, ttMove, ss);

    // Akumulator cech musi być gotowy, żeby dzieci liczyły tylko różnicę.
    NNUE::ensure(pos);

    const Color us = pos.side_to_move();
    const int originalAlpha = alpha;
    Move bestMove = MOVE_NONE;
    int bestScore = -VALUE_INFINITE;
    int legalMoves = 0;
    int quietCount = 0;

    for (int i = 0; i < count; ++i) {
        int bestIndex = i;
        for (int j = i + 1; j < count; ++j)
            if (list[j].score > list[bestIndex].score)
                bestIndex = j;
        std::swap(list[i], list[bestIndex]);

        const Move move = list[i].move;
        const bool isCapture = pos.piece_on(move.to()) != NO_PIECE
                            || move.flags() == FLAG_EN_PASSANT;
        const bool isQuiet = !isCapture && !move.promo();
        if (isQuiet)
            ++quietCount;

        // Przycinanie ruchów cichych i ofiar.
        if (!rootNode && !pvNode && !inCheck && bestScore > -VALUE_MATE + MAX_PLY) {
            if (isQuiet) {
                if (depth <= 8 && staticEval + 120 + 90 * depth <= alpha)
                    continue;
                if (quietCount > (3 + depth * depth) / (improving ? 1 : 2))
                    continue;
                if (depth <= 6 && !see_ge(pos, move, -60 * depth))
                    continue;
            } else if (depth <= 6 && !see_ge(pos, move, -180 * depth)) {
                continue;
            }
        }

        if (move.flags() == FLAG_CASTLE && !pos.legal(move))
            continue;

        const Piece movedPiece = pos.piece_on(move.from());
        pos.make_move(move);
        if (pos.is_attacked(pos.king_square(us), pos.side_to_move())) {
            pos.unmake_move(move);
            continue;
        }
        ++legalMoves;

        (ss + 1)->currentMove = move;
        (ss + 1)->movedPiece = movedPiece;

        const int newDepth = depth - 1;
        int score;

        if (legalMoves == 1) {
            score = -negamax(pos, newDepth, -beta, -alpha, ply + 1, false, ss + 1);
        } else {
            int reduction = 0;
            if (depth >= 3 && legalMoves > 2 && isQuiet) {
                reduction = LMR[std::min(depth, MAX_PLY)][std::min(legalMoves, 63)];
                if (pvNode) --reduction;
                if (!improving) ++reduction;
                if (cutNode) ++reduction;
                // Killers i posunięcia z dobrą historią rzadko są stratą czasu,
                // więc redukujemy je ostrożniej.
                if (move == ss->killers[0] || move == ss->killers[1]) --reduction;
                reduction -= std::clamp(history_value(pos, move, ss) / 1400, -2, 2);
                reduction = std::clamp(reduction, 0, std::max(0, newDepth - 1));
            }

            score = -negamax(pos, newDepth - reduction, -alpha - 1, -alpha, ply + 1, true,
                             ss + 1);
            if (score > alpha && reduction > 0)
                score = -negamax(pos, newDepth, -alpha - 1, -alpha, ply + 1, !cutNode, ss + 1);
            if (score > alpha && score < beta)
                score = -negamax(pos, newDepth, -beta, -alpha, ply + 1, false, ss + 1);
        }

        pos.unmake_move(move);

        if (shared->stop.load(std::memory_order_relaxed))
            return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = move;
        }

        if (score > alpha) {
            alpha = score;
            ss->pv[0] = move;
            const int childLength = std::min((ss + 1)->pvLen, MAX_PLY - ply - 1);
            std::copy_n((ss + 1)->pv, childLength, ss->pv + 1);
            ss->pvLen = childLength + 1;

            if (score >= beta) {
                update_stats(pos, move, depth, ss, list, i);
                break;
            }
        }
    }

    if (legalMoves == 0)
        return inCheck ? -VALUE_MATE + ply : 0;

    const int bound = bestScore >= beta ? BOUND_LOWER
                    : (bestScore <= originalAlpha ? BOUND_UPPER : BOUND_EXACT);
    TT.store(pos.key(), depth, value_to_tt(bestScore, ply), bound, bestMove, staticEval);

    return bestScore;
}

int Search::qsearch(Position& pos, int alpha, int beta, int ply, Stack* ss) {
    if (should_stop())
        return 0;
    if (ply > seldepth)
        seldepth = ply;

    shared->nodes.fetch_add(1, std::memory_order_relaxed);

    ss->pvLen = 0;

    if (ply >= MAX_PLY_SEARCH)
        return Eval::evaluate(pos);
    if (pos.is_draw())
        return 0;

    const bool inCheck = pos.in_check();
    ss->inCheck = inCheck;

    bool ttHit = false;
    const TTEntry tte = TT.probe(pos.key(), ttHit);
    Move ttMove = ttHit ? Move(tte.move) : MOVE_NONE;
    if (ttMove && (ttMove.from() >= 64 || ttMove.to() >= 64))
        ttMove = MOVE_NONE;
    if (ttHit && tte.depth == 0) {
        const int value = value_from_tt(tte.value, ply);
        if (tte.bound == BOUND_EXACT || (tte.bound == BOUND_LOWER && value >= beta)
            || (tte.bound == BOUND_UPPER && value <= alpha))
            return value;
    }

    int bestScore = -VALUE_INFINITE;
    Move bestMove = MOVE_NONE;
    ss->staticEval = VALUE_NONE;
    if (!inCheck) {
        bestScore = Eval::evaluate(pos);
        ss->staticEval = bestScore;
        if (bestScore >= beta)
            return bestScore;
        if (bestScore > alpha)
            alpha = bestScore;
    }
    const int originalAlpha = alpha;

    Move* pseudo = ss->pseudoMoves;
    ScoredMove* list = ss->scoredMoves;
    const int count = MoveGen::generate_pseudo(pos, pseudo, !inCheck);
    for (int i = 0; i < count; ++i)
        list[i].move = pseudo[i];
    score_moves(pos, list, count, ttMove, ss);

    NNUE::ensure(pos);

    const Color us = pos.side_to_move();
    int legalMoves = 0;

    for (int i = 0; i < count; ++i) {
        int bestIndex = i;
        for (int j = i + 1; j < count; ++j)
            if (list[j].score > list[bestIndex].score)
                bestIndex = j;
        std::swap(list[i], list[bestIndex]);

        const Move move = list[i].move;
        const bool isCapture = pos.piece_on(move.to()) != NO_PIECE
                            || move.flags() == FLAG_EN_PASSANT;

        if (!inCheck) {
            if (!isCapture && !move.promo())
                continue;
            if (isCapture) {
                const Piece victim = move.flags() == FLAG_EN_PASSANT
                    ? make_piece(~us, PAWN) : pos.piece_on(move.to());
                if (bestScore + SeeValue[piece_type(victim)] + 200 <= alpha)
                    continue;
                if (!see_ge(pos, move, 0))
                    continue;
            }
        }

        if (move.flags() == FLAG_CASTLE && !pos.legal(move))
            continue;

        const Piece movedPiece = pos.piece_on(move.from());
        pos.make_move(move);
        if (pos.is_attacked(pos.king_square(us), pos.side_to_move())) {
            pos.unmake_move(move);
            continue;
        }
        ++legalMoves;

        (ss + 1)->currentMove = move;
        (ss + 1)->movedPiece = movedPiece;

        const int score = -qsearch(pos, -beta, -alpha, ply + 1, ss + 1);
        pos.unmake_move(move);

        if (shared->stop.load(std::memory_order_relaxed))
            return 0;

        if (score > bestScore) {
            bestScore = score;
            bestMove = move;
            if (score > alpha) {
                alpha = score;
                ss->pv[0] = move;
                const int childLength = std::min((ss + 1)->pvLen, MAX_PLY - ply - 1);
                std::copy_n((ss + 1)->pv, childLength, ss->pv + 1);
                ss->pvLen = childLength + 1;
                if (score >= beta)
                    break;
            }
        }
    }

    if (inCheck && legalMoves == 0)
        return -VALUE_MATE + ply;

    const int bound = bestScore >= beta ? BOUND_LOWER
                    : (bestScore <= originalAlpha ? BOUND_UPPER : BOUND_EXACT);
    TT.store(pos.key(), 0, value_to_tt(bestScore, ply), bound, bestMove, ss->staticEval);
    return bestScore;
}

void Search::run_iterative(Position& pos, int maxDepth) {
    auto stack = std::make_unique<Stack[]>(MAX_PLY + 4);
    Stack* rootStack = stack.get() + 2;

    int previousScore = 0;
    int completed = 0;
    Move previousRootMove = MOVE_NONE;
    double bestMoveChanges = 0.0;
    const int startDepth = helperId > 0 ? 1 + (helperId % 3) : 1;


    for (int depth = startDepth; depth <= maxDepth; ++depth) {
        seldepth = 0;
        for (int i = 0; i < MAX_PLY + 4; ++i)
            stack[i].pvLen = 0;

        int alpha = -VALUE_INFINITE;
        int beta = VALUE_INFINITE;
        if (depth >= 4 && completed >= 3 && std::abs(previousScore) < VALUE_MATE - MAX_PLY) {
            alpha = std::max(-VALUE_INFINITE, previousScore - 22);
            beta = std::min(VALUE_INFINITE, previousScore + 22);
        }

        int score = 0;
        while (true) {
            score = negamax(pos, depth, alpha, beta, 0, false, rootStack);
            if (shared->stop.load(std::memory_order_relaxed))
                return;
            if (score <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-VALUE_INFINITE, score - 45);
            } else if (score >= beta) {
                beta = std::min(VALUE_INFINITE, score + 45);
            } else {
                break;
            }
        }

        const Move rootMove = rootStack->pvLen > 0 ? rootStack->pv[0] : MOVE_NONE;
        // Jak często zmienia się najlepszy ruch – miara niestabilności pozycji.
        bestMoveChanges = bestMoveChanges * 0.7
            + (completed > 0 && rootMove != previousRootMove ? 1.0 : 0.0);
        if (rootMove)
            publish(rootMove, depth);
        previousRootMove = rootMove;
        completed = depth;
        previousScore = score;


        if (!silent) {
            const uint64_t nodes = shared->nodes.load(std::memory_order_relaxed);
            const int elapsed = std::max(1, elapsed_ms());
            std::ostringstream line;
            line << "info depth " << depth << " seldepth " << seldepth << " score ";
            if (std::abs(score) > VALUE_MATE - MAX_PLY) {
                const int plies = VALUE_MATE - std::abs(score);
                const int mate = (plies + 1) / 2 * (score > 0 ? 1 : -1);
                line << "mate " << mate;
            } else {
                line << "cp " << score;
            }
            line << " nodes " << nodes << " nps " << nodes * 1000 / uint64_t(elapsed)
                 << " time " << elapsed << " pv";
            for (int i = 0; i < rootStack->pvLen; ++i) {
                const std::string move = move_to_uci(rootStack->pv[i]);
                if (move.empty())
                    break;
                line << ' ' << move;
            }
            std::lock_guard<std::mutex> lock(UCIOutputMutex);
            std::cout << line.str() << std::endl;
        }

        if (std::abs(score) > VALUE_MATE - MAX_PLY)
            return;
        if (!silent && depth >= 5
            && shared->useTimeLimit.load(std::memory_order_relaxed)
            && !shared->pondering.load(std::memory_order_relaxed)) {
            const int softLimit = shared->softLimitMs.load(std::memory_order_relaxed);
            const int hardLimit = shared->hardLimitMs.load(std::memory_order_relaxed);
            // Niestabilny korzeń (najlepszy ruch wciąż się zmienia) dostaje więcej czasu.
            const int effective = std::min(hardLimit,
                int(softLimit * (1.0 + 0.35 * bestMoveChanges)));
            if (softLimit > 0 && elapsed_ms() >= effective)
                return;
        }
    }
}

void Search::go(const Position& position, const SearchLimits& limits, int threads) {
    best = MOVE_NONE;
    if (!history)
        history = std::make_unique<History>();

    shared = std::make_shared<SearchShared>();
    shared->stop.store(false, std::memory_order_relaxed);
    shared->nodes.store(0, std::memory_order_relaxed);
    const auto startMs = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    shared->startMs.store(startMs, std::memory_order_relaxed);
    shared->bestResult.store(0, std::memory_order_relaxed);
    shared->pondering.store(limits.ponder, std::memory_order_relaxed);
    shared->nodeLimit = limits.nodes;
    seldepth = 0;


    auto rootStorage = std::make_unique<Position>(position);
    Position& root = *rootStorage;
    Move legal[MAX_MOVES];
    const int legalCount = MoveGen::generate_legal(root, legal);
    if (legalCount == 0)
        return;
    best = legal[0];
    const auto waitForPonder = [&] {
        if (!shared->pondering.load(std::memory_order_relaxed))
            return;
        std::unique_lock<std::mutex> lock(shared->ponderMutex);
        shared->ponderCondition.wait(lock, [&] {
            return shared->stop.load(std::memory_order_relaxed)
                || !shared->pondering.load(std::memory_order_relaxed);
        });
    };

    // Ruch z książki Polyglot (jeśli wczytana i włączona opcją OwnBook).

    if (Book::enabled()) {
        const Move bookMove = Book::probe(root);
        if (bookMove) {
            best = bookMove;
            {
                std::lock_guard<std::mutex> lock(UCIOutputMutex);
                std::cout << "info string book move " << move_to_uci(bookMove) << std::endl;
            }
            waitForPonder();
            return;
        }

    }

    // Syzygy: ruch z tablic DTZ w korzeniu (gwarantuje zachowanie wyniku WDL).
    if (TBUseRoot && Tablebases::available() && TBCardinality > 0
        && popcount(root.occupancy()) <= TBCardinality && root.castling_rights() == 0) {
        int tbScore = 0;
        int success = 0;
        const Move tbMove = Tablebases::probe_root(root, tbScore, success);
        if (success && tbMove) {
            best = tbMove;
            {
                std::lock_guard<std::mutex> lock(UCIOutputMutex);
                std::cout << "info string Syzygy root move "
                          << move_to_uci(tbMove) << std::endl;
            }
            waitForPonder();
            return;
        }

    }

    const int maxDepth = limits.depth > 0 ? std::min(limits.depth, MAX_PLY_SEARCH)
                                          : MAX_PLY_SEARCH;
    if (!limits.infinite && limits.movetime > 0) {
        shared->useTimeLimit.store(true, std::memory_order_relaxed);
        shared->softLimitMs.store(limits.movetime, std::memory_order_relaxed);
        shared->hardLimitMs.store(limits.movetime, std::memory_order_relaxed);
    } else if (!limits.infinite && limits.depth <= 0) {
        const int allocation = time_for_move(limits, root.side_to_move());
        if (allocation > 0) {
            const int remaining = root.side_to_move() == WHITE ? limits.wtime : limits.btime;
            const int increment = root.side_to_move() == WHITE ? limits.winc : limits.binc;
            const int reserve = std::min(remaining / 20, 40 + increment / 2);
            const int hardBudget = std::max(1, remaining - reserve);
            shared->useTimeLimit.store(true, std::memory_order_relaxed);
            shared->softLimitMs.store(allocation, std::memory_order_relaxed);
            shared->hardLimitMs.store(int(std::min<int64_t>(hardBudget,
                int64_t(allocation) + std::max(5, allocation / 2))),
                std::memory_order_relaxed);
        }

    }

    threads = std::clamp(threads, 1, 32);
    std::vector<std::thread> helpers;
    std::vector<std::unique_ptr<Search>> workers;

    for (int i = 1; i < threads; ++i) {
        workers.push_back(std::make_unique<Search>());
        Search* worker = workers.back().get();
        worker->shared = shared;
        worker->helperId = i;
        worker->silent = true;
        worker->history = std::make_unique<History>();
        auto copy = std::make_shared<Position>(root);
        helpers.emplace_back([worker, copy, maxDepth]() {
            worker->run_iterative(*copy, maxDepth);
        });
    }

    run_iterative(root, maxDepth);

    if (shared->pondering.load(std::memory_order_relaxed)) {
        std::unique_lock<std::mutex> lock(shared->ponderMutex);
        shared->ponderCondition.wait(lock, [&] {
            return shared->stop.load(std::memory_order_relaxed)
                || !shared->pondering.load(std::memory_order_relaxed);
        });
    }

    shared->stop.store(true, std::memory_order_relaxed);
    for (auto& helper : helpers)
        helper.join();

    const Move published(uint32_t(shared->bestResult.load(std::memory_order_relaxed)));
    if (published)
        best = published;

}
