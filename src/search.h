#pragma once

#include "position.h"
#include "tbprobe.h"
#include "tt.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>


inline std::mutex UCIOutputMutex;

struct SearchLimits {
    int movetime = 0;
    int wtime = 0;
    int btime = 0;
    int winc = 0;
    int binc = 0;
    int movestogo = 0;
    int depth = 0;
    uint64_t nodes = 0;
    bool infinite = false;
    bool ponder = false;
};


// Stan współdzielony przez wszystkie wątki jednego wyszukiwania.
struct SearchShared {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> nodes{0};
    std::atomic<int64_t> startMs{0};

    std::atomic<int> softLimitMs{0};
    std::atomic<int> hardLimitMs{0};
    std::atomic<bool> useTimeLimit{false};
    std::atomic<uint64_t> bestResult{0};
    std::atomic<bool> pondering{false};
    uint64_t nodeLimit = 0;
    std::mutex ponderMutex;
    std::condition_variable ponderCondition;
};


class Search {
public:
    struct ScoredMove {
        Move move;
        int score = 0;
        int seeValue = 0;
    };

    struct Stack {
        Move pv[MAX_PLY];
        int pvLen = 0;
        Move killers[2] = { MOVE_NONE, MOVE_NONE };
        Move currentMove = MOVE_NONE;
        Piece movedPiece = NO_PIECE;
        int staticEval = 0;
        bool inCheck = false;
        Move pseudoMoves[MAX_MOVES];
        ScoredMove scoredMoves[MAX_MOVES];
    };

    void init();
    void clear();
    void go(const Position& pos, const SearchLimits& limits, int threads = 1);
    void stop();
    void ponderhit();
    Move best_move() const { return best; }

    void wait() {}

private:
    struct History {
        int16_t butterfly[COLOR_NB][SQUARE_NB][SQUARE_NB];
        int16_t continuation[PIECE_NB][SQUARE_NB][PIECE_NB][SQUARE_NB];
        // Which piece captured on which square, ordered against the victim type.
        int16_t capture[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB + 1];
        Move counter[PIECE_NB][SQUARE_NB];
        void clear();
    };

    std::shared_ptr<SearchShared> shared;
    std::unique_ptr<History> history;
    Move best = MOVE_NONE;
    int seldepth = 0;
    bool silent = false;
    int helperId = 0;

    void run_iterative(Position& pos, int maxDepth);
    void publish(Move move, int depth);

    bool should_stop();
    int elapsed_ms() const;
    int time_for_move(const SearchLimits& limits, Color stm) const;
    int probe_tablebases(const Position& pos, int ply);

    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool cutNode, Stack* ss);
    int qsearch(Position& pos, int alpha, int beta, int ply, Stack* ss);
    void score_moves(const Position& pos, ScoredMove* list, int count, Move ttMove, Stack* ss) const;
    int history_value(const Position& pos, Move move, Stack* ss) const;
    int capture_history(const Position& pos, Move move) const;
    void update_stats(const Position& pos, Move bestMove, int depth, Stack* ss,
                      ScoredMove* list, int tried);
    void update_history(int16_t& entry, int bonus) const;
};
