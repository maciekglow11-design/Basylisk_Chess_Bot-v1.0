#include "strategy.h"

#include "bitboard.h"

#include <algorithm>

StrategyConfig Strategy;

namespace {

constexpr PieceType PIECES_ATTACKING[] = { KNIGHT, BISHOP, ROOK, QUEEN };

constexpr Bitboard CENTRE = 0x0000001818000000ULL;  // d4 e4 d5 e5
constexpr Bitboard WIDE   = 0x00003C3C3C3C0000ULL;  // c4..f5

inline Bitboard file_bb(int file) { return 0x0101010101010101ULL << file; }
inline Bitboard king_ring(Square s) { return Bitboards::KingAttacks[s] | square_bb(s); }

int non_pawn_material(const Position& pos) {
    return 320 * popcount(pos.pieces(KNIGHT)) + 330 * popcount(pos.pieces(BISHOP))
         + 500 * popcount(pos.pieces(ROOK)) + 900 * popcount(pos.pieces(QUEEN));
}

int game_phase(const Position& pos) {
    return std::clamp(non_pawn_material(pos) * 100 / 6400, 0, 100);
}

// Passed / isolated / blocked pawns. Same shape as the handcrafted evaluator so
// neutral style weights reproduce the previous evaluation exactly.
int pawn_structure_score(const Position& pos, Color c) {
    int score = 0;
    const Bitboard enemyPawns = pos.pieces(PAWN, ~c);
    const Bitboard own = pos.pieces(PAWN, c);
    Bitboard pawns = own;
    while (pawns) {
        const Square s = pop_lsb(pawns);
        const int r = s / 8;
        const int f = s % 8;

        Bitboard front = 0;
        if (c == WHITE) {
            for (int rr = r + 1; rr < 8; ++rr) front |= 0xFFULL << (rr * 8);
        } else {
            for (int rr = r - 1; rr >= 0; --rr) front |= 0xFFULL << (rr * 8);
        }
        const Bitboard adjacent = (f > 0 ? file_bb(f - 1) : 0) | file_bb(f)
                                | (f < 7 ? file_bb(f + 1) : 0);
        if (!(enemyPawns & front & adjacent))
            score += 20 + (c == WHITE ? r : 7 - r) * 10;

        Bitboard neighbours = 0;
        if (f > 0) neighbours |= file_bb(f - 1);
        if (f < 7) neighbours |= file_bb(f + 1);
        if (!(own & neighbours))
            score -= 15;
    }
    return score;
}

// Defended and blocked pawns: the "viscosity" of the structure.
int pawn_tension(const Position& pos, Color c) {
    int tension = 0;
    const Bitboard own = pos.pieces(PAWN, c);
    const Bitboard enemyPawns = pos.pieces(PAWN, ~c);
    Bitboard pawns = own;
    while (pawns) {
        const Square s = pop_lsb(pawns);
        tension += popcount(Bitboards::PawnAttacks[~c][s] & own);
        const Square ahead = Square(s + (c == WHITE ? 8 : -8));
        if (ahead >= 0 && ahead < 64 && test_bit(enemyPawns, ahead))
            ++tension;
    }
    return tension;
}

// Locked and doubled pawns: how closed the structure is. 0 = open, 255 = wall.
int pawn_closedness(const Position& pos) {
    int locked = 0;
    for (Color c : {WHITE, BLACK}) {
        const Bitboard enemyPawns = pos.pieces(PAWN, ~c);
        const Bitboard own = pos.pieces(PAWN, c);
        Bitboard pawns = own;
        while (pawns) {
            const Square s = pop_lsb(pawns);
            const Square ahead = Square(s + (c == WHITE ? 8 : -8));
            if (ahead >= 0 && ahead < 64 && test_bit(enemyPawns, ahead))
                ++locked;
        }
        for (int f = 0; f < 8; ++f)
            if (popcount(own & file_bb(f)) > 1)
                ++locked;
    }
    return std::clamp(locked * 26, 0, 255);
}

// How much the opponent's pieces press into our half (their attacking intent).
int opponent_aggression(const Position& pos) {
    const Color them = ~pos.side_to_move();
    const Bitboard ourHalf = pos.side_to_move() == WHITE ? 0x00000000FFFFFFFFULL
                                                        : 0xFFFFFFFF00000000ULL;
    const Bitboard occ = pos.occupancy();
    Bitboard attacks = 0;
    for (PieceType pt : PIECES_ATTACKING) {
        Bitboard b = pos.pieces(pt, them);
        while (b) attacks |= pos.attacks_from(pt, pop_lsb(b), occ);
    }
    return std::clamp(popcount(attacks & ourHalf) * 12, 0, 255);
}

} // namespace

const char* style_name(StyleProfile profile) {
    switch (profile) {
        case STYLE_AGGRESSIVE: return "aggressive";
        case STYLE_SQUEEZE: return "squeeze";
        case STYLE_DISRUPTIVE: return "disruptive";
        default: return "solid";
    }
}

const char* waypoint_name(WaypointKind kind) {
    switch (kind) {
        case WP_MOBILITY: return "mobility";
        case WP_KING_PRESSURE: return "king-pressure";
        case WP_PAWN_LEVER: return "pawn-lever";
        default: return "space";
    }
}

// ---------------------------------------------------------------------------
// 2. Adaptive style shifting
// ---------------------------------------------------------------------------
void StyleManager::reset() {
    *this = StyleManager{};
}

void StyleManager::observe(const Position& pos, int deepScore, int shallowScore) {
    phase = game_phase(pos);
    closedness = pawn_closedness(pos);
    aggression = opponent_aggression(pos);

    if (deepScore != NO_SCORE && std::abs(deepScore) < 20000 && std::abs(shallowScore) < 20000) {
        // Disagreement between the shallow static evaluation and the last deep
        // search result is a cheap proxy for tactical volatility.
        const int swing = std::abs(deepScore - shallowScore);
        volatility = std::clamp(volatility * 5 / 8 + std::min(swing, 140) / 2, 0, 255);
    }
}

StyleProfile StyleManager::choose() const {
    if (Strategy.styleMode >= 1 && Strategy.styleMode <= int(STYLE_NB))
        return StyleProfile(Strategy.styleMode - 1);
    if (volatility > 165 || phase < 12)
        return STYLE_SOLID;      // sharp or endgame: do not bend the evaluation
    if (closedness > 120)
        return STYLE_SQUEEZE;    // locked structures reward slow squeezing
    if (aggression > 150)
        return STYLE_DISRUPTIVE; // opponent attacks: destabilise their coordination
    if (phase > 55)
        return STYLE_AGGRESSIVE;
    return STYLE_SOLID;
}

void StyleManager::update() {
    profile = choose();
    static const StyleWeights table[STYLE_NB] = {
        //            mob  pawn  king  init  tens  disr
        /* solid      */ {100, 110,  90,  90,  90,   0},
        /* aggressive */ {115,  95, 145, 125, 100,  50},
        /* squeeze    */ {135, 115, 100, 125, 135,  70},
        /* disruptive */ {105,  95, 120, 115, 150, 130},
    };
    weights = table[profile];
}

// ---------------------------------------------------------------------------
// Shared features
// ---------------------------------------------------------------------------
void collect_features(const Position& pos, EvalFeatures& f) {
    const Bitboard occ = pos.occupancy();
    for (Color c : {WHITE, BLACK}) {
        Bitboard attacks = 0;
        for (PieceType pt : PIECES_ATTACKING) {
            Bitboard b = pos.pieces(pt, c);
            while (b) attacks |= pos.attacks_from(pt, pop_lsb(b), occ);
        }
        f.attacked[c] = attacks;

        const Bitboard enemyHalf = c == WHITE ? 0xFFFFFFFF00000000ULL : 0x00000000FFFFFFFFULL;
        const Bitboard enemyPieces = pos.pieces(~c);
        const Bitboard enemyKing = king_ring(pos.king_square(~c));

        f.mobility[c] = popcount(attacks & ~pos.pieces(c));
        f.space[c] = popcount(attacks & enemyHalf);
        f.kingPressure[c] = popcount(attacks & enemyKing);
        f.piecePressure[c] = popcount(attacks & enemyPieces);
        f.pawnScore[c] = pawn_structure_score(pos, c);
        f.tension[c] = pawn_tension(pos, c);
    }
}

// ---------------------------------------------------------------------------
// 2. Style modulation (White point of view, centipawns)
// ---------------------------------------------------------------------------
int style_term(const EvalFeatures& f, const StyleWeights& w) {
    const int mobility = (f.mobility[WHITE] - f.mobility[BLACK]) * 2;
    const int pawns    = f.pawnScore[WHITE] - f.pawnScore[BLACK];
    const int space    = (f.space[WHITE] - f.space[BLACK]) * 2;
    const int king     = (f.kingPressure[WHITE] - f.kingPressure[BLACK]) * 6;
    const int pressure = (f.piecePressure[WHITE] - f.piecePressure[BLACK]) * 4;
    const int tension  = (f.tension[WHITE] - f.tension[BLACK]) * 3;

    int v = (w.mobility - 100) * mobility / 100;
    v += (w.pawnStructure - 100) * pawns / 100;
    v += (w.initiative - 100) * space / 100;
    v += (w.kingSafety - 100) * king / 100;
    v += w.disruption * pressure / 100;
    v += (w.tension - 100) * tension / 100;

    return std::clamp(v, -HYBRID_TERM_CAP, HYBRID_TERM_CAP);
}

// ---------------------------------------------------------------------------
// 3. Waypoints
// ---------------------------------------------------------------------------
void generate_waypoints(const Position& pos, StrategicContext& ctx) {
    ctx.clear();
    if (Strategy.waypointStrength <= 0)
        return;

    const Color us = pos.side_to_move();
    const Color them = ~us;
    const int phase = game_phase(pos);
    const int horizon = 10 + phase / 10;  // 10..20 plies

    EvalFeatures f;
    collect_features(pos, f);

    Bitboard leverTargets = 0;
    Bitboard enemyPawns = pos.pieces(PAWN, them);
    while (enemyPawns) {
        const Square s = pop_lsb(enemyPawns);
        leverTargets |= Bitboards::PawnAttacks[them][s];
    }
    const Bitboard enemyPieces = pos.pieces(them) & ~pos.pieces(KING, them);
    const Bitboard ring = king_ring(pos.king_square(them));

    struct Candidate {
        WaypointKind kind;
        Bitboard targets;
        int weight;
    };
    Candidate candidates[4];
    int n = 0;

    candidates[n++] = { WP_SPACE, CENTRE | WIDE,
                        6 + std::max(0, f.space[us] - f.space[them]) };
    if (phase > 15)
        candidates[n++] = { WP_KING_PRESSURE, ring, 4 + f.kingPressure[us] * 2 };
    if (leverTargets)
        candidates[n++] = { WP_PAWN_LEVER, leverTargets, 5 + popcount(leverTargets) * 2 };
    if (enemyPieces)
        candidates[n++] = { WP_MOBILITY, enemyPieces, 4 + f.piecePressure[us] };

    std::stable_sort(candidates, candidates + n,
                     [](const Candidate& a, const Candidate& b) { return a.weight > b.weight; });

    for (int i = 0; i < n && ctx.count < 3; ++i) {
        if (candidates[i].weight < 8 || !candidates[i].targets)
            continue;
        Waypoint& wp = ctx.wp[ctx.count++];
        wp.kind = candidates[i].kind;
        wp.targets = candidates[i].targets;
        wp.weight = std::min(candidates[i].weight, 24);
        wp.horizon = horizon;
    }

    ctx.pressure = (f.space[us] - f.space[them]) + (f.piecePressure[us] - f.piecePressure[them]);
    ctx.active = ctx.count > 0;
}

int waypoint_eval(const StrategicContext& ctx, const EvalFeatures& f) {
    if (!ctx.active)
        return 0;

    int v = 0;
    for (int i = 0; i < ctx.count; ++i) {
        const Waypoint& wp = ctx.wp[i];
        const int ours = popcount(f.attacked[WHITE] & wp.targets);
        const int theirs = popcount(f.attacked[BLACK] & wp.targets);
        v += (ours - theirs) * wp.weight;
    }
    return std::clamp(v / 6, -HYBRID_TERM_CAP, HYBRID_TERM_CAP);
}

int waypoint_move_bonus(const Position& pos, Move move, const StrategicContext& ctx) {
    if (!ctx.active)
        return 0;

    const Square to = move.to();
    const Piece moved = pos.piece_on(move.from());
    if (moved == NO_PIECE)
        return 0;

    const PieceType pt = PieceType(piece_type(moved));
    const Bitboard occ = (pos.occupancy() ^ square_bb(move.from())) | square_bb(to);

    int bonus = 0;
    for (int i = 0; i < ctx.count; ++i) {
        const Waypoint& wp = ctx.wp[i];
        if (test_bit(wp.targets, to)) {
            bonus += wp.weight;
            continue;
        }
        if (pt == PAWN || pt == KING)
            continue;
        if (pos.attacks_from(pt, to, occ) & wp.targets)
            bonus += wp.weight / 2;
    }
    return bonus;
}

// ---------------------------------------------------------------------------
// 4. Entropy
// ---------------------------------------------------------------------------
EntropyInfo measure_entropy(const Position& pos) {
    EntropyInfo info;
    const Color us = pos.side_to_move();
    const Bitboard occ = pos.occupancy();

    Bitboard attacks = 0;
    for (PieceType pt : PIECES_ATTACKING) {
        Bitboard b = pos.pieces(pt, us);
        while (b) attacks |= pos.attacks_from(pt, pop_lsb(b), occ);
    }

    info.branching = popcount(attacks & ~pos.pieces(us));
    info.tension = popcount(attacks & pos.pieces(~us));
    info.value = std::clamp(info.branching * 6 + info.tension * 9 + game_phase(pos) / 4, 0, 255);
    return info;
}
