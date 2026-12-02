#pragma once

// ===========================================================================
// Hybrid strategic layer for Basylisk.
//
// Four cooperating components, each independently switchable so the engine can
// always fall back to plain alpha-beta + NNUE:
//
//   1. OCDS safety filter       - root move certification (implemented in
//                                 search.cpp: Search::certify_and_select)
//   2. Adaptive style shifting  - style_term(): tilts the evaluation toward a
//                                 phase/opponent dependent profile
//   3. Waypoint search strategy - generate_waypoints() / waypoint_eval():
//                                 mid-term structural goals over a 10..20 ply
//                                 horizon, used by eval and move ordering
//   4. Entropy allocation       - measure_entropy() + depth/time allocation
//                                 inside the search
//
// Every term is expressed in centipawns from White's point of view and is
// capped, so the layers can only bend the evaluation, never overrule tactics.
// ===========================================================================

#include "position.h"

#include <cstdint>

constexpr int NO_SCORE = 32001;

// Per-layer and combined caps for the hybrid evaluation terms (centipawns).
constexpr int HYBRID_TERM_CAP = 55;
constexpr int HYBRID_TOTAL_CAP = 75;

// ---------------------------------------------------------------------------
// Configuration (exposed through UCI, read-only while a search is running).
// ---------------------------------------------------------------------------
struct StrategyConfig {
    int styleStrength    = 40;   // 0..100  adaptive evaluation modulation
    int styleMode        = 0;    // 0 auto, 1 solid, 2 aggressive, 3 squeeze, 4 disruptive
    int waypointStrength = 40;   // 0..100  hierarchical waypoint bias
    int entropyStrength  = 50;   // 0..100  entropy-driven depth allocation
    // Filtr OCDS jest domyślnie wyłączony: w meczu samowzględnym (60 partii,
    // 5+0.1s) kosztował ~30-50 Elo, bo rezerwował 20% budżetu czasu na
    // ponowne weryfikowanie ruchów korzenia i nadpisywał najlepszy wynik.
    // Kod i opcja UCI zostają — przy OCDSDelta > 0 filtr działa jak wcześniej.
    int ocdsDelta        = 0;    // centipawns of tolerated bound loss; 0 disables
    int ocdsMinDepth     = 8;    // do not certify below this nominal depth
    int ocdsVerifyPct    = 50;   // verification depth as a percentage of nominal
    int ocdsMaxMoves     = 6;    // how many root moves are certified
};

extern StrategyConfig Strategy;

// ---------------------------------------------------------------------------
// 2. Adaptive style shifting
// ---------------------------------------------------------------------------
enum StyleProfile : int {
    STYLE_SOLID = 0,
    STYLE_AGGRESSIVE,
    STYLE_SQUEEZE,
    STYLE_DISRUPTIVE,
    STYLE_NB
};

const char* style_name(StyleProfile profile);

// Weights are per-mille of the engine's baseline handcrafted terms. A weight of
// 100 leaves the corresponding term untouched, so an all-100 profile adds
// exactly zero to the evaluation.
struct StyleWeights {
    int mobility      = 100;
    int pawnStructure = 100;
    int kingSafety    = 100;
    int initiative    = 100;
    int tension       = 100;
    int disruption    = 0;
};

// Tracks phase, pawn-structure closedness, opponent aggression and evaluation
// volatility across moves and derives the style weights for the next search.
struct StyleManager {
    StyleProfile profile = STYLE_SOLID;
    int phase = 100;        // 100 = full opening material, 0 = bare kings
    int closedness = 0;     // 0..255
    int aggression = 0;     // 0..255, opponent pressure on our half
    int volatility = 0;     // 0..255, EMA of shallow/deep evaluation disagreement
    StyleWeights weights;

    void reset();
    void observe(const Position& pos, int deepScore, int shallowScore);
    StyleProfile choose() const;
    void update();
};

// ---------------------------------------------------------------------------
// 3. Waypoint / hierarchical strategic search
// ---------------------------------------------------------------------------
enum WaypointKind : int {
    WP_MOBILITY = 0,
    WP_SPACE,
    WP_KING_PRESSURE,
    WP_PAWN_LEVER,
    WP_NB
};

const char* waypoint_name(WaypointKind kind);

struct Waypoint {
    Bitboard targets = 0;  // squares whose control advances the goal
    int weight = 0;
    int horizon = 0;       // plies the goal is expected to matter
    WaypointKind kind = WP_SPACE;
};

struct StrategicContext {
    Waypoint wp[3];
    int count = 0;
    int pressure = 0;      // space / piece-pressure advantage in our favour
    bool active = false;

    void clear() { *this = StrategicContext{}; }
};

// Builds the structural waypoints for the side to move (once per search).
void generate_waypoints(const Position& pos, StrategicContext& ctx);

// ---------------------------------------------------------------------------
// Shared evaluation features (one attack pass feeds every strategic term)
// ---------------------------------------------------------------------------
struct EvalFeatures {
    Bitboard attacked[COLOR_NB] = {0, 0};  // union of knight/bishop/rook/queen attacks
    int pawnScore[COLOR_NB] = {0, 0};      // passed / isolated / blocked pawns
    int mobility[COLOR_NB] = {0, 0};       // attacked squares not occupied by own pieces
    int space[COLOR_NB] = {0, 0};          // attacked squares in the enemy half
    int kingPressure[COLOR_NB] = {0, 0};   // attacks on the enemy king ring
    int piecePressure[COLOR_NB] = {0, 0};  // attacks on enemy pieces
    int tension[COLOR_NB] = {0, 0};        // defended and blocked pawns (viscosity)
};

void collect_features(const Position& pos, EvalFeatures& features);

// White-relative centipawn value of the waypoint progress encoded in `features`.
int waypoint_eval(const StrategicContext& ctx, const EvalFeatures& features);

// Move-ordering bonus (0..~30) for moves that advance a waypoint.
int waypoint_move_bonus(const Position& pos, Move move, const StrategicContext& ctx);

// White-relative centipawn modulation produced by the active style weights.
int style_term(const EvalFeatures& features, const StyleWeights& weights);

// ---------------------------------------------------------------------------
// 4. Entropy-driven compute allocation
// ---------------------------------------------------------------------------
struct EntropyInfo {
    int value = 0;      // 0..255 decision entropy of the position
    int branching = 0;  // pseudo-mobility of the side to move
    int tension = 0;    // pieces of the opponent we attack
};

EntropyInfo measure_entropy(const Position& pos);

// ---------------------------------------------------------------------------
// Evaluation context handed to Eval::evaluate() by the search.
// ---------------------------------------------------------------------------
struct EvalContext {
    const StrategicContext* strategy = nullptr;
    const StyleWeights* style = nullptr;
    int styleScale = 0;      // 0..100, 0 disables the style layer entirely
    int waypointScale = 0;   // 0..100, 0 disables the waypoint layer

    bool active() const {
        return (style && styleScale > 0) || (strategy && waypointScale > 0 && strategy->count > 0);
    }
};
