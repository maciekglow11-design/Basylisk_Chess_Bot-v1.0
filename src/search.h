#pragma once

#include "position.h"
#include "strategy.h"
#include "tbprobe.h"
#include "tt.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>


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

    // Jeden ruch korzenia z pełnym wynikiem iteracji; filtr OCDS porównuje
    // wszystkie ruchy korzenia, nie tylko PV.
    struct RootMove {
        Move move = MOVE_NONE;
        int score = -32000;
        int previousScore = -32000;
        int bound = -32000;      // certyfikowane dolne ograniczenie (OCDS)
        int entropy = 0;
        bool certified = false;
    };

    void init();
    void clear();
    void go(const Position& pos, const SearchLimits& limits, int threads = 1);
    void stop();
    void ponderhit();
    Move best_move() const { return best; }

    // Diagnostyka warstw strategicznych dla bieżącej pozycji (komenda UCI).
    void describe_strategy(const Position& pos);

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

    // --- warstwa hybrydowa -------------------------------------------------
    StyleManager style;
    StrategicContext strategy;
    EvalContext evalCtx;
    std::vector<RootMove> rootMoves;
    int stableDepth = 0;   // ostatnia w pełni ukończona iteracja
    int lastScore = 0;
    bool haveLastScore = false;
    int entropyBudget = 0; // pozostałe rozszerzenia entropijne w iteracji
    int entropyUsed = 0;   // licznik rozszerzeń entropijnych w wyszukiwaniu
    Move ocdsChoice = MOVE_NONE;
    int ocdsDepth = 0;

    void run_iterative(Position& pos, int maxDepth);
    void publish(Move move, int depth);

    // 1. OCDS: certyfikacja dolnych ograniczeń ruchów korzenia.
    void certify_and_select(Position& pos, int depth, Stack* rootStack);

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
