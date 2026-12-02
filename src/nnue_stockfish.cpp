#include "nnue_stockfish.h"

#include "bitboard.h"
#include "filepath.h"
#include "types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define BASYLISK_HAS_SSE2 1
#endif

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define BASYLISK_HAS_AVX2_DISPATCH 1
// AVX-512BW jest kompilowane jako osobne funkcje z atrybutem target, więc
// binarka pozostaje przenośna, a wybór ścieżki odbywa się raz, przy starcie.
#define BASYLISK_HAS_AVX512_DISPATCH 1
#endif

namespace NNUE::Stockfish2026 {
namespace {

constexpr int kL1 = 1024;
constexpr int kL2 = 32;
constexpr int kL3 = 32;
constexpr int kRawLayerStacks = 192;
constexpr int kPsqDimensions = 67584;
constexpr int kPsqBlockDimensions = 22528;
constexpr int kThreatDimensions = 59808;
constexpr int kPairDimensions = 4560;
constexpr int kPsNb = 11 * 64;
constexpr uint32_t kLayerStackTableHash = 0x5A7AB1E5u;
constexpr uint32_t kFeatureTransformerHash = 0xA3060B95u;
constexpr uint32_t kArchitectureHash = 0x63337116u;
constexpr uint32_t kNetworkHash = 0x9A4FCB66u;
constexpr std::size_t kCacheSize = 512;
constexpr int kThreatMap[6][6] = {
    { -1, 0, -1, 1, -1, -1 },
    { 0, 1, 2, 3, 4, -1 },
    { 0, 1, 2, 3, -1, -1 },
    { 0, 1, 2, 3, -1, -1 },
    { 0, 1, 2, 3, 4, -1 },
    { -1, -1, -1, -1, -1, -1 }
};
constexpr int kThreatTargetCounts[6] = { 4, 10, 8, 8, 10, 0 };

struct NetworkStack {
    std::array<int32_t, kL2> fc0Bias{};
    std::array<int8_t, kL2 * kL1> fc0Weights{};
    std::array<int32_t, kL3> fc1Bias{};
    std::array<int8_t, kL3 * (kL2 * 2)> fc1Weights{};
    int32_t fc2Bias = 0;
    std::array<int8_t, kL2 * 4> fc2Weights{};
};

struct Network {
    std::array<int16_t, kL1> featureBias{};
    std::vector<int8_t> threatWeights;
    std::vector<int8_t> pairWeights;
    std::vector<int8_t> psqWeights;
    std::array<uint16_t, kRawLayerStacks> layerStackFallback{};
    std::array<uint16_t, kRawLayerStacks> layerStackIndex{};
    std::vector<NetworkStack> stacks;
};

struct Accumulator {
    int16_t values[COLOR_NB][kL1]{};
};

struct FeatureLists {
    std::vector<uint32_t> psq;
    std::vector<uint32_t> threats;
    std::vector<uint32_t> pawnPairs;
};

struct FeatureSnapshot {
    FeatureLists byPerspective[COLOR_NB];
    int psqBlock[COLOR_NB]{};
};

struct CacheEntry {
    uint64_t key = 0;
    uint64_t generation = 0;
    int index = -1;
    Accumulator accumulator;
    FeatureSnapshot features;
};

struct ThreatLuts {
    uint32_t featureBase[PIECE_NB][PIECE_NB][2]{};
    uint16_t squareOffset[PIECE_TYPE_NB][SQUARE_NB][SQUARE_NB]{};
};

Network network;
bool networkLoaded = false;
std::string networkFile;
std::string networkError = "not loaded";
std::atomic<uint64_t> networkGeneration{ 1 };
thread_local CacheEntry accumulatorCache[kCacheSize];

// Wykrywanie ISA wykonujemy raz. Wcześniej każde wywołanie update_row pytało o
// AVX2 przez funkcję z lokalną statyczną, co przy ~20 aktualizacjach na węzeł
// dawało miliony zbędnych wywołań.
#if defined(BASYLISK_HAS_AVX2_DISPATCH)
const bool cpuHasAvx2 = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
}();
const bool cpuHasAvx512 = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
}();
#endif

int square_rank(Square square) { return square >> 3; }
int square_file(Square square) { return square & 7; }

Bitboard pawn_attacks(Color color, Square square) {
    const int rank = square_rank(square) + (color == WHITE ? 1 : -1);
    if (rank < 0 || rank >= 8)
        return 0;
    Bitboard attacks = 0;
    for (int file : { square_file(square) - 1, square_file(square) + 1 })
        if (file >= 0 && file < 8)
            attacks |= Bitboard(1) << (rank * 8 + file);
    return attacks;
}

Bitboard attacks_from(PieceType type, Color color, Square square, Bitboard occupancy) {
    const int rank = square_rank(square);
    const int file = square_file(square);
    Bitboard attacks = 0;

    if (type == PAWN)
        return pawn_attacks(color, square);

    if (type == KNIGHT) {
        static constexpr int offsets[8][2] = {
            { 1, 2 }, { 2, 1 }, { 2, -1 }, { 1, -2 },
            { -1, -2 }, { -2, -1 }, { -2, 1 }, { -1, 2 }
        };
        for (const auto& offset : offsets) {
            const int r = rank + offset[0];
            const int f = file + offset[1];
            if (r >= 0 && r < 8 && f >= 0 && f < 8)
                attacks |= Bitboard(1) << (r * 8 + f);
        }
        return attacks;
    }

    if (type == KING) {
        for (int dr = -1; dr <= 1; ++dr)
            for (int df = -1; df <= 1; ++df) {
                const int r = rank + dr;
                const int f = file + df;
                if ((dr || df) && r >= 0 && r < 8 && f >= 0 && f < 8)
                    attacks |= Bitboard(1) << (r * 8 + f);
            }
        return attacks;
    }

    static constexpr int directions[8][2] = {
        { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 },
        { 1, 1 }, { 1, -1 }, { -1, 1 }, { -1, -1 }
    };
    const int first = type == BISHOP ? 4 : 0;
    const int last = type == ROOK ? 4 : 8;
    for (int direction = first; direction < last; ++direction) {
        int r = rank + directions[direction][0];
        int f = file + directions[direction][1];
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            const Square target = r * 8 + f;
            attacks |= Bitboard(1) << target;
            if (occupancy & (Bitboard(1) << target))
                break;
            r += directions[direction][0];
            f += directions[direction][1];
        }
    }
    return attacks;
}

// Attack set of a piece for the per-node feature scan. The magic tables are much
// cheaper than walking rays square by square.
Bitboard fast_attacks(PieceType type, Color color, Square square, Bitboard occupancy) {
    switch (type) {
        case PAWN:   return Bitboards::PawnAttacks[color][square];
        case KNIGHT: return Bitboards::KnightAttacks[square];
        case BISHOP: return bishop_attacks(square, occupancy);
        case ROOK:   return rook_attacks(square, occupancy);
        case QUEEN:  return queen_attacks(square, occupancy);
        case KING:   return Bitboards::KingAttacks[square];
        default:     return 0;
    }
}

const ThreatLuts& threat_luts() {
    static const ThreatLuts tables = [] {
        ThreatLuts result{};
        std::array<uint32_t, PIECE_TYPE_NB> pieceOffsets{};

        for (int type = PAWN; type <= KING; ++type) {
            uint32_t offset = 0;
            for (Square from = 0; from < SQUARE_NB; ++from) {
                const Bitboard below = attacks_from(PieceType(type), BLACK, from, 0);
                const Bitboard above = attacks_from(PieceType(type), WHITE, from, 0);
                for (Square to = 0; to < SQUARE_NB; ++to) {
                    const Bitboard directional = to < from ? below : above;
                    const Bitboard lowerSquares = to == 0 ? 0 : (Bitboard(1) << to) - 1;
                    result.squareOffset[type][from][to] = uint16_t(
                        offset + popcount(directional & lowerSquares));
                }
                if (type != PAWN || (from >= SQ_A2 && from <= SQ_H7))
                    offset += popcount(above);
            }
            pieceOffsets[type] = offset;
        }

        uint32_t cumulativeOffset = 0;
        for (Piece attacker = 0; attacker < PIECE_NB; ++attacker) {
            const PieceType attackerType = PieceType(piece_type(attacker));
            const Color attackerColor = piece_color(attacker);
            const uint32_t pieceOffset = pieceOffsets[attackerType];
            const uint32_t validTargets = kThreatTargetCounts[attackerType];

            for (Piece attacked = 0; attacked < PIECE_NB; ++attacked) {
                const PieceType attackedType = PieceType(piece_type(attacked));
                const Color attackedColor = piece_color(attacked);
                const int map = kThreatMap[attackerType][attackedType];
                const bool enemy = attackerColor != attackedColor;
                const bool semiExcluded = attackerType == attackedType
                    && (enemy || attackerType != PAWN);
                const bool excluded = map < 0;
                const uint32_t feature = cumulativeOffset
                    + (uint32_t(attackedColor) * (validTargets / 2) + uint32_t((std::max)(map, 0)))
                        * pieceOffset;
                result.featureBase[attacker][attacked][0] = excluded
                    ? kThreatDimensions : feature;
                result.featureBase[attacker][attacked][1] = excluded || semiExcluded
                    ? kThreatDimensions : feature;
            }
            cumulativeOffset += validTargets * pieceOffset;
        }
        return result;
    }();
    return tables;
}

unsigned king_orientation(Color perspective, Square kingSquare) {
    const bool leftHalf = square_file(kingSquare) < 4;
    return perspective == WHITE ? (leftHalf ? 7u : 0u) : (leftHalf ? 63u : 56u);
}

int king_bucket(Color perspective, Square kingSquare) {
    const int rank = square_rank(kingSquare);
    const int file = square_file(kingSquare);
    const int mirroredFile = (std::min)(file, 7 - file);
    return perspective == WHITE ? 4 * (7 - rank) + mirroredFile
                                : 4 * rank + mirroredFile;
}

int piece_square_offset(Color perspective, Piece piece) {
    const PieceType type = PieceType(piece_type(piece));
    if (type == KING)
        return 10 * 64;
    return int(type) * 128 + (piece_color(piece) == perspective ? 0 : 64);
}

[[maybe_unused]] uint32_t psq_index(Color perspective, Square square, Piece piece,
                                   Square kingSquare) {
    const int orientedSquare = square ^ int(king_orientation(perspective, kingSquare));
    return uint32_t(orientedSquare + piece_square_offset(perspective, piece)
                    + king_bucket(perspective, kingSquare) * kPsNb);
}

int psq_block(const Position& pos, Color perspective) {
    if (pos.pieces(QUEEN, ~perspective))
        return 2;
    return (pos.pieces(QUEEN) | pos.pieces(ROOK)) ? 1 : 0;
}

uint32_t threat_index(const ThreatLuts& luts,
                      Color perspective,
                      Piece attacker,
                      Square from,
                      Square to,
                      Piece attacked,
                      Square kingSquare) {
    const unsigned orientation = king_orientation(perspective, kingSquare);
    const Square fromOriented = Square(unsigned(from) ^ orientation);
    const Square toOriented = Square(unsigned(to) ^ orientation);
    const Piece attackerOriented = make_piece(Color(piece_color(attacker) ^ perspective),
                                              PieceType(piece_type(attacker)));
    const Piece attackedOriented = make_piece(Color(piece_color(attacked) ^ perspective),
                                             PieceType(piece_type(attacked)));
    const uint32_t base = luts.featureBase[attackerOriented][attackedOriented]
        [fromOriented < toOriented];
    return base + luts.squareOffset[piece_type(attacker)][fromOriented][toOriented];
}

uint32_t pawn_pair_index(Color perspective,
                         Square firstSquare,
                         Piece firstPiece,
                         Square secondSquare,
                         Piece secondPiece,
                         Square kingSquare) {
    const unsigned orientation = king_orientation(perspective, kingSquare);
    const Square firstOriented = Square(unsigned(firstSquare) ^ orientation);
    const Square secondOriented = Square(unsigned(secondSquare) ^ orientation);
    const uint32_t firstId = 48u * uint32_t(piece_color(firstPiece) ^ perspective)
        + uint32_t(firstOriented - SQ_A2);
    const uint32_t secondId = 48u * uint32_t(piece_color(secondPiece) ^ perspective)
        + uint32_t(secondOriented - SQ_A2);
    const uint32_t high = (std::max)(firstId, secondId);
    const uint32_t low = (std::min)(firstId, secondId);
    return high * (high - 1) / 2 + low;
}

template<typename T>
bool read_values(std::istream& stream, T* destination, std::size_t count) {
    static_assert(std::is_integral_v<T>);
    if (count > std::size_t((std::numeric_limits<std::streamsize>::max)()) / sizeof(T))
        return false;
    const auto byteCount = std::streamsize(count * sizeof(T));
    stream.read(reinterpret_cast<char*>(destination), byteCount);
    if (!stream)
        return false;
    if constexpr (std::endian::native == std::endian::big) {
        for (std::size_t i = 0; i < count; ++i) {
            auto* bytes = reinterpret_cast<unsigned char*>(destination + i);
            std::reverse(bytes, bytes + sizeof(T));
        }
    }
    return true;
}

template<typename T>
bool read_scalar(std::istream& stream, T& value) {
    return read_values(stream, &value, 1);
}

bool read_byte_vector(std::istream& stream, std::vector<int8_t>& values, std::size_t count) {
    if (count > std::size_t((std::numeric_limits<std::streamsize>::max)()))
        return false;
    values.resize(count);
    stream.read(reinterpret_cast<char*>(values.data()), std::streamsize(count));
    return bool(stream);
}

bool read_network(std::istream& stream, Network& candidate, std::string& error) {
    uint32_t version = 0;
    uint32_t networkHash = 0;
    uint32_t descriptionSize = 0;
    if (!read_scalar(stream, version) || !read_scalar(stream, networkHash)
        || !read_scalar(stream, descriptionSize)) {
        error = "truncated Stockfish NNUE header";
        return false;
    }
    if (version != kFileVersion) {
        error = "unsupported Stockfish NNUE file version";
        return false;
    }
    if (networkHash != kNetworkHash) {
        error = "incompatible Stockfish NNUE architecture hash";
        return false;
    }
    if (descriptionSize > 1024 * 1024) {
        error = "invalid Stockfish NNUE description size";
        return false;
    }
    stream.ignore(std::streamsize(descriptionSize));
    if (!stream) {
        error = "truncated Stockfish NNUE description";
        return false;
    }

    uint32_t layerStackHash = 0;
    uint32_t rawLayerStacks = 0;
    uint32_t storedLayerStacks = 0;
    if (!read_scalar(stream, layerStackHash) || !read_scalar(stream, rawLayerStacks)
        || !read_scalar(stream, storedLayerStacks)
        || layerStackHash != kLayerStackTableHash || rawLayerStacks != kRawLayerStacks
        || storedLayerStacks == 0 || storedLayerStacks > kRawLayerStacks) {
        error = "invalid Stockfish NNUE layer-stack table";
        return false;
    }

    uint32_t stored = 0;
    for (int index = 0; index < kRawLayerStacks; ++index) {
        uint16_t& fallback = candidate.layerStackFallback[index];
        if (!read_scalar(stream, fallback) || fallback >= kRawLayerStacks) {
            error = "invalid Stockfish NNUE layer-stack fallback";
            return false;
        }
        if (fallback == index)
            candidate.layerStackIndex[index] = uint16_t(stored++);
    }
    if (stored != storedLayerStacks) {
        error = "inconsistent Stockfish NNUE layer-stack count";
        return false;
    }
    for (int index = 0; index < kRawLayerStacks; ++index) {
        const uint16_t fallback = candidate.layerStackFallback[index];
        if (candidate.layerStackFallback[fallback] != fallback) {
            error = "invalid Stockfish NNUE fallback chain";
            return false;
        }
        candidate.layerStackIndex[index] = candidate.layerStackIndex[fallback];
    }

    uint32_t featureHash = 0;
    if (!read_scalar(stream, featureHash) || featureHash != kFeatureTransformerHash
        || !read_values(stream, candidate.featureBias.data(), candidate.featureBias.size())
        || !read_byte_vector(stream, candidate.threatWeights,
                             std::size_t(kThreatDimensions) * kL1)
        || !read_byte_vector(stream, candidate.pairWeights,
                             std::size_t(kPairDimensions) * kL1)
        || !read_byte_vector(stream, candidate.psqWeights,
                             std::size_t(kPsqDimensions) * kL1)) {
        error = "invalid or truncated Stockfish NNUE feature transformer";
        return false;
    }

    candidate.stacks.resize(storedLayerStacks);
    for (NetworkStack& stack : candidate.stacks) {
        uint32_t architectureHash = 0;
        if (!read_scalar(stream, architectureHash) || architectureHash != kArchitectureHash
            || !read_values(stream, stack.fc0Bias.data(), stack.fc0Bias.size())
            || !read_values(stream, stack.fc0Weights.data(), stack.fc0Weights.size())
            || !read_values(stream, stack.fc1Bias.data(), stack.fc1Bias.size())
            || !read_values(stream, stack.fc1Weights.data(), stack.fc1Weights.size())
            || !read_scalar(stream, stack.fc2Bias)
            || !read_values(stream, stack.fc2Weights.data(), stack.fc2Weights.size())) {
            error = "invalid or truncated Stockfish NNUE layer parameters";
            return false;
        }
    }

    if (stream.peek() != std::char_traits<char>::eof()) {
        error = "trailing data in Stockfish NNUE file";
        return false;
    }
    return true;
}

void sort_unique(std::vector<uint32_t>& indices) {
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
}

// Emits the psq features already sorted by index: the groups are walked in
// ascending feature-offset order (own pawns 0, their pawns 64, own knights 128,
// ... kings 640) and inside a group in ascending oriented-square order. The list
// therefore needs no sort, which is the hottest part of the per-node feature
// collection.
// Wstawia wartość do listy zachowując porządek rosnący. Lista jest już
// posortowana w obrębie grupy cech, więc cofanie to kilka zamian.
inline void push_sorted(std::vector<uint32_t>& list, uint32_t value) {
    list.push_back(value);
    std::size_t index = list.size() - 1;
    while (index > 0 && list[index - 1] > value) {
        list[index] = list[index - 1];
        --index;
    }
    list[index] = value;
}

void append_psq_features(const Position& pos, Color perspective, FeatureLists& features) {
    const Square kingSquare = pos.king_square(perspective);
    const unsigned orientation = king_orientation(perspective, kingSquare);
    const int bucketBase = king_bucket(perspective, kingSquare) * kPsNb;

    // Cechy psq muszą być emitowane rosnąco, bo różnica względem pozycji
    // rodzica liczy się bez sortowania. Wcześniej każda grupa przeglądała
    // wszystkie 64 pola (640 iteracji na perspektywę); teraz iterujemy po
    // bitach bierek i wstawiamy wynik na miejsce w obrębie grupy.
    for (int type = PAWN; type < KING; ++type) {
        for (int side = 0; side < 2; ++side) {
            const Color color = Color(piece_color(perspective) ^ side);
            Bitboard pieces = pos.pieces(PieceType(type), color);
            if (!pieces)
                continue;
            const int base = bucketBase
                + piece_square_offset(perspective, make_piece(color, PieceType(type)));
            while (pieces) {
                const Square square = pop_lsb(pieces);
                push_sorted(features.psq, uint32_t((unsigned(square) ^ orientation) + base));
            }
        }
    }

    const int kingBase = bucketBase + piece_square_offset(perspective, make_piece(WHITE, KING));
    Bitboard kings = pos.pieces(KING);
    while (kings) {
        const Square square = pop_lsb(kings);
        push_sorted(features.psq, uint32_t((unsigned(square) ^ orientation) + kingBase));
    }
}

void append_threat_features(const Position& pos, Color perspective, FeatureLists& features) {
    const ThreatLuts& luts = threat_luts();
    const Square kingSquare = pos.king_square(perspective);
    const Bitboard occupancy = pos.occupancy();
    const Bitboard pawnTargets = pos.pieces(KNIGHT) | pos.pieces(ROOK);
    const Bitboard minorSliderTargets = pos.pieces(PAWN) | pos.pieces(KNIGHT)
        | pos.pieces(BISHOP) | pos.pieces(ROOK);
    const Bitboard queenTargets = minorSliderTargets | pos.pieces(QUEEN);

    for (Color color : { WHITE, BLACK }) {
        Bitboard pawns = pos.pieces(PAWN, color);
        while (pawns) {
            const Square from = pop_lsb(pawns);
            Bitboard targets = fast_attacks(PAWN, color, from, occupancy) & pawnTargets;
            const Piece attacker = make_piece(color, PAWN);
            while (targets) {
                const Square to = pop_lsb(targets);
                const uint32_t index = threat_index(luts, perspective, attacker, from, to,
                                                    pos.piece_on(to), kingSquare);
                if (index < kThreatDimensions)
                    features.threats.push_back(index);
            }
        }

        for (PieceType type = KNIGHT; type < KING; type = PieceType(type + 1)) {
            Bitboard pieces = pos.pieces(type, color);
            const Bitboard targetsMask = type == KNIGHT || type == QUEEN
                ? queenTargets : minorSliderTargets;
            const Piece attacker = make_piece(color, type);
            while (pieces) {
                const Square from = pop_lsb(pieces);
                Bitboard targets = fast_attacks(type, color, from, occupancy) & targetsMask;
                while (targets) {
                    const Square to = pop_lsb(targets);
                    const uint32_t index = threat_index(luts, perspective, attacker, from, to,
                                                        pos.piece_on(to), kingSquare);
                    if (index < kThreatDimensions)
                        features.threats.push_back(index);
                }
            }
        }
    }
}

void append_pawn_pair_features(const Position& pos, Color perspective, FeatureLists& features) {
    const Square kingSquare = pos.king_square(perspective);
    std::array<Square, 16> pawnSquares{};
    std::array<Piece, 16> pawnPieces{};
    int pawnCount = 0;
    for (Square square = 0; square < SQUARE_NB; ++square) {
        const Piece piece = pos.piece_on(square);
        if (piece != NO_PIECE && piece_type(piece) == PAWN) {
            pawnSquares[pawnCount] = square;
            pawnPieces[pawnCount] = piece;
            ++pawnCount;
        }
    }

    for (int first = 0; first < pawnCount; ++first)
        for (int second = first + 1; second < pawnCount; ++second) {
            if (std::abs(square_file(pawnSquares[first]) - square_file(pawnSquares[second])) > 1)
                continue;
            const uint32_t index = pawn_pair_index(perspective, pawnSquares[first],
                                                   pawnPieces[first], pawnSquares[second],
                                                   pawnPieces[second], kingSquare);
            if (index < kPairDimensions)
                features.pawnPairs.push_back(index);
        }
}

// Fills `snapshot` in place, reusing its buffers: this runs for every searched
// node, so letting the vectors keep their capacity avoids thousands of heap
// allocations per millisecond.
void collect_features(const Position& pos, FeatureSnapshot& snapshot) {
    for (Color perspective : { WHITE, BLACK }) {
        FeatureLists& features = snapshot.byPerspective[perspective];
        features.psq.clear();
        features.threats.clear();
        features.pawnPairs.clear();
        if (features.psq.capacity() < 40)
            features.psq.reserve(40);
        if (features.threats.capacity() < 384)
            features.threats.reserve(384);
        if (features.pawnPairs.capacity() < 64)
            features.pawnPairs.reserve(64);
        snapshot.psqBlock[perspective] = psq_block(pos, perspective);
        append_psq_features(pos, perspective, features);
        append_threat_features(pos, perspective, features);
        append_pawn_pair_features(pos, perspective, features);
        sort_unique(features.threats);
        sort_unique(features.pawnPairs);
    }
}

#if defined(BASYLISK_HAS_AVX2_DISPATCH)
// One feature row is 1024 int16 lanes, added for every feature that appears or
// disappears when the accumulator is carried from parent to child. Doing that
// scalar is the single most expensive part of the evaluation; with AVX2 it is
// 32 saturating vector adds instead of 1024 scalar ones.
__attribute__((target("avx2")))
void update_row_avx2(int16_t* accumulator, const int8_t* row, int sign) {
    for (int index = 0; index < kL1; index += 32) {
        const __m256i low = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + index)));
        const __m256i high = _mm256_cvtepi8_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + index + 16)));
        __m256i valuesLow = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(accumulator + index));
        __m256i valuesHigh = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(accumulator + index + 16));
        if (sign > 0) {
            valuesLow = _mm256_adds_epi16(valuesLow, low);
            valuesHigh = _mm256_adds_epi16(valuesHigh, high);
        } else {
            valuesLow = _mm256_subs_epi16(valuesLow, low);
            valuesHigh = _mm256_subs_epi16(valuesHigh, high);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(accumulator + index), valuesLow);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(accumulator + index + 16), valuesHigh);
    }
}

// AVX-512BW: 32 lanes per instruction instead of two half-width AVX2 ops, so
// the per-feature accumulator update costs roughly half the instructions.
__attribute__((target("avx512f,avx512bw")))
void update_row_avx512(int16_t* accumulator, const int8_t* row, int sign) {
    for (int index = 0; index < kL1; index += 32) {
        const __m512i delta = _mm512_cvtepi8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + index)));
        __m512i values = _mm512_loadu_si512(reinterpret_cast<const void*>(accumulator + index));
        values = sign > 0 ? _mm512_adds_epi16(values, delta)
                          : _mm512_subs_epi16(values, delta);
        _mm512_storeu_si512(reinterpret_cast<void*>(accumulator + index), values);
    }
}
#endif

void update_row(int16_t* accumulator, const std::vector<int8_t>& weights,
                uint32_t feature, int sign) {
    const int8_t* row = weights.data() + std::size_t(feature) * kL1;
#if defined(BASYLISK_HAS_AVX2_DISPATCH)
    if (cpuHasAvx512) {
        update_row_avx512(accumulator, row, sign);
        return;
    }
    if (cpuHasAvx2) {
        update_row_avx2(accumulator, row, sign);
        return;
    }
#endif
    for (int index = 0; index < kL1; ++index)
        accumulator[index] = int16_t(std::clamp(
            int32_t(accumulator[index]) + sign * int32_t(row[index]), -32768, 32767));
}

void update_psq_row(int16_t* accumulator, uint32_t feature, int block, int sign) {
    const uint32_t indexedFeature = uint32_t(block * kPsqBlockDimensions) + feature;
    update_row(accumulator, network.psqWeights, indexedFeature, sign);
}

template<typename Update>
void apply_feature_diff(const std::vector<uint32_t>& oldFeatures,
                        const std::vector<uint32_t>& newFeatures,
                        Update&& update) {
    std::size_t oldIndex = 0;
    std::size_t newIndex = 0;
    while (oldIndex < oldFeatures.size() || newIndex < newFeatures.size()) {
        if (newIndex == newFeatures.size()
            || (oldIndex < oldFeatures.size() && oldFeatures[oldIndex] < newFeatures[newIndex])) {
            update(oldFeatures[oldIndex++], -1);
        } else if (oldIndex == oldFeatures.size()
                   || newFeatures[newIndex] < oldFeatures[oldIndex]) {
            update(newFeatures[newIndex++], 1);
        } else {
            ++oldIndex;
            ++newIndex;
        }
    }
}

void refresh_perspective(Accumulator& accumulator,
                         const FeatureSnapshot& features,
                         Color perspective) {
    int16_t* values = accumulator.values[perspective];
    std::copy(network.featureBias.begin(), network.featureBias.end(), values);
    const FeatureLists& lists = features.byPerspective[perspective];
    for (uint32_t feature : lists.psq)
        update_psq_row(values, feature, features.psqBlock[perspective], 1);
    for (uint32_t feature : lists.threats)
        update_row(values, network.threatWeights, feature, 1);
    for (uint32_t feature : lists.pawnPairs)
        update_row(values, network.pairWeights, feature, 1);
}

void update_perspective(Accumulator& accumulator,
                        const FeatureSnapshot& previous,
                        const FeatureSnapshot& current,
                        Color perspective) {
    int16_t* values = accumulator.values[perspective];
    const FeatureLists& oldLists = previous.byPerspective[perspective];
    const FeatureLists& newLists = current.byPerspective[perspective];

    if (previous.psqBlock[perspective] != current.psqBlock[perspective]) {
        refresh_perspective(accumulator, current, perspective);
        return;
    } else {
        apply_feature_diff(oldLists.psq, newLists.psq, [&](uint32_t feature, int sign) {
            update_psq_row(values, feature, current.psqBlock[perspective], sign);
        });
    }
    apply_feature_diff(oldLists.threats, newLists.threats, [&](uint32_t feature, int sign) {
        update_row(values, network.threatWeights, feature, sign);
    });
    apply_feature_diff(oldLists.pawnPairs, newLists.pawnPairs, [&](uint32_t feature, int sign) {
        update_row(values, network.pairWeights, feature, sign);
    });
}

const CacheEntry& compute(const Position& pos) {
    const uint64_t generation = networkGeneration.load(std::memory_order_relaxed);
    const int index = pos.state_index();
    CacheEntry& entry = accumulatorCache[std::size_t(index) & (kCacheSize - 1)];
    if (entry.index == index && entry.key == pos.key() && entry.generation == generation)
        return entry;

    const CacheEntry* parent = nullptr;
    if (index > 0) {
        const CacheEntry& candidate = accumulatorCache[std::size_t(index - 1) & (kCacheSize - 1)];
        if (candidate.index == index - 1 && candidate.key == pos.key_at(index - 1)
            && candidate.generation == generation)
            parent = &candidate;
    }

    // The child slot is a different cache line than the parent slot, so filling
    // it in place keeps the parent's feature lists valid for the diff below.
    FeatureSnapshot& features = entry.features;
    collect_features(pos, features);

    if (parent) {
        entry.accumulator = parent->accumulator;
        for (Color perspective : { WHITE, BLACK })
            update_perspective(entry.accumulator, parent->features, features, perspective);
    } else {
        for (Color perspective : { WHITE, BLACK })
            refresh_perspective(entry.accumulator, features, perspective);
    }

    entry.index = index;
    entry.key = pos.key();
    entry.generation = generation;
    return entry;
}

int layer_stack(const Position& pos) {
    const Color sideToMove = pos.side_to_move();
    const int band = (popcount(pos.occupancy()) - 1) / 4;
    const int queens = 2 * bool(pos.pieces(QUEEN, sideToMove))
        + bool(pos.pieces(QUEEN, ~sideToMove));
    constexpr Bitboard queenSide = 0x0F0F0F0F0F0F0F0FULL;
    const Bitboard pawns = pos.pieces(PAWN);
    const int layout = !pawns ? 2 : ((pawns & queenSide) && (pawns & ~queenSide) ? 0 : 1);
    const auto officers = [&](Color color) {
        return popcount(pos.pieces(color) & ~(pos.pieces(PAWN, color) | pos.pieces(KING, color)));
    };
    const bool many = (std::max)(officers(WHITE), officers(BLACK)) >= 2;
    const int rawIndex = ((band * 4 + queens) * 3 + layout) * 2 + int(many);
    return network.layerStackIndex[rawIndex];
}

#if defined(BASYLISK_HAS_AVX2_DISPATCH)
__attribute__((target("avx2")))
int32_t dot_product_avx2(const int8_t* weights, const uint8_t* input, int count) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i vectorSum = _mm256_setzero_si256();
    int index = 0;
    for (; index + 32 <= count; index += 32) {
        const __m256i packedWeights = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(weights + index));
        const __m256i packedInput = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(input + index));
        const __m256i pairs = _mm256_maddubs_epi16(packedInput, packedWeights);
        vectorSum = _mm256_add_epi32(vectorSum, _mm256_madd_epi16(pairs, ones));
    }

    alignas(32) int32_t partial[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(partial), vectorSum);
    int32_t sum = 0;
    for (int lane : partial)
        sum += lane;
    for (; index < count; ++index)
        sum += int32_t(weights[index]) * int32_t(input[index]);
    return sum;
}

// AVX-512BW: 64 bytes per vpmaddubsw instead of 32.
__attribute__((target("avx512f,avx512bw")))
int32_t dot_product_avx512(const int8_t* weights, const uint8_t* input, int count) {
    const __m512i ones = _mm512_set1_epi16(1);
    __m512i vectorSum = _mm512_setzero_si512();
    int index = 0;
    for (; index + 64 <= count; index += 64) {
        const __m512i packedWeights = _mm512_loadu_si512(
            reinterpret_cast<const void*>(weights + index));
        const __m512i packedInput = _mm512_loadu_si512(
            reinterpret_cast<const void*>(input + index));
        const __m512i pairs = _mm512_maddubs_epi16(packedInput, packedWeights);
        vectorSum = _mm512_add_epi32(vectorSum, _mm512_madd_epi16(pairs, ones));
    }

    alignas(64) int32_t partial[16];
    _mm512_storeu_si512(reinterpret_cast<void*>(partial), vectorSum);
    int32_t sum = 0;
    for (int lane : partial)
        sum += lane;
    for (; index < count; ++index)
        sum += int32_t(weights[index]) * int32_t(input[index]);
    return sum;
}
#endif

int32_t dot_product(const int8_t* weights, const uint8_t* input, int count) {
#if defined(BASYLISK_HAS_AVX2_DISPATCH)
    if (cpuHasAvx512)
        return dot_product_avx512(weights, input, count);
    if (cpuHasAvx2)
        return dot_product_avx2(weights, input, count);
#endif
    int32_t sum = 0;
    int index = 0;
#if defined(BASYLISK_HAS_SSE2)
    const __m128i zero = _mm_setzero_si128();
    const __m128i ones = _mm_set1_epi16(1);
    __m128i vectorSum = zero;
    for (; index + 8 <= count; index += 8) {
        const __m128i packedWeights = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(weights + index));
        const __m128i weightSigns = _mm_cmpgt_epi8(zero, packedWeights);
        const __m128i weightWords = _mm_unpacklo_epi8(packedWeights, weightSigns);
        const __m128i packedInput = _mm_loadl_epi64(
            reinterpret_cast<const __m128i*>(input + index));
        const __m128i inputWords = _mm_unpacklo_epi8(packedInput, zero);
        const __m128i products = _mm_mullo_epi16(weightWords, inputWords);
        vectorSum = _mm_add_epi32(vectorSum, _mm_madd_epi16(products, ones));
    }
    alignas(16) int32_t partial[4];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(partial), vectorSum);
    sum = partial[0] + partial[1] + partial[2] + partial[3];
#endif
    for (; index < count; ++index)
        sum += int32_t(weights[index]) * int32_t(input[index]);
    return sum;
}

uint8_t square_activation(int32_t value, int weightScaleBits) {
    const int64_t wide = value;
    const int shift = 2 * weightScaleBits + 7;
    return uint8_t(std::min<int64_t>(127, (wide * wide) >> shift));
}

uint8_t clipped_activation(int32_t value, int weightScaleBits) {
    return uint8_t(std::clamp(value >> weightScaleBits, 0, 127));
}

int propagate(const NetworkStack& stack, const uint8_t* transformed) {
    int32_t fc0[kL2];
    for (int output = 0; output < kL2; ++output) {
        const int8_t* weights = stack.fc0Weights.data() + std::size_t(output) * kL1;
        fc0[output] = stack.fc0Bias[output] + dot_product(weights, transformed, kL1);
    }

    uint8_t fc0Activations[kL2 * 2];
    for (int index = 0; index < kL2; ++index) {
        fc0Activations[index] = square_activation(fc0[index], 7);
        fc0Activations[kL2 + index] = clipped_activation(fc0[index], 7);
    }

    int32_t fc1[kL3];
    std::copy(stack.fc1Bias.begin(), stack.fc1Bias.end(), fc1);
    for (int input = 0; input < kL2 * 2; ++input)
        for (int output = 0; output < kL3; ++output)
            fc1[output] += int32_t(stack.fc1Weights[std::size_t(output) * (kL2 * 2) + input])
                * fc0Activations[input];

    uint8_t fc1Activations[kL3 * 2];
    for (int index = 0; index < kL3; ++index) {
        fc1Activations[index] = square_activation(fc1[index], 6);
        fc1Activations[kL3 + index] = clipped_activation(fc1[index], 6);
    }

    uint8_t concatenated[kL2 * 2 + kL3 * 2];
    std::copy(fc0Activations, fc0Activations + kL2 * 2, concatenated);
    std::copy(fc1Activations, fc1Activations + kL3 * 2, concatenated + kL2 * 2);
    const int32_t output = stack.fc2Bias + dot_product(stack.fc2Weights.data(), concatenated,
                                                       int(std::size(concatenated)));
    const int32_t skip = fc0[kL2 - 2] - fc0[kL2 - 1];
    const int64_t scaled = int64_t(output + skip) * (600 * 16)
        / (128 * (1 << 6) * 2);
    return int(scaled / 16);
}

#if defined(BASYLISK_HAS_AVX2_DISPATCH)
__attribute__((target("avx2")))
void transformed_half_avx2(const int16_t* values, uint8_t* out) {
    const __m256i zero = _mm256_setzero_si256();
    const __m256i limit = _mm256_set1_epi16(255);
    for (int index = 0; index < kL1 / 2; index += 16) {
        __m256i first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(values + index));
        __m256i second = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(values + index + kL1 / 2));
        first = _mm256_min_epi16(_mm256_max_epi16(first, zero), limit);
        second = _mm256_min_epi16(_mm256_max_epi16(second, zero), limit);
        // Values are clamped to 0..255, so the 16-bit product is exact and the
        // logical shift by 9 is the same integer division the scalar path does.
        const __m256i product = _mm256_mullo_epi16(first, second);
        const __m256i scaled = _mm256_srli_epi16(product, 9);
        __m256i packed = _mm256_packus_epi16(scaled, scaled);
        packed = _mm256_permute4x64_epi64(packed, 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + index),
                         _mm256_castsi256_si128(packed));
    }
}
#endif

#if defined(BASYLISK_HAS_AVX2_DISPATCH)
__attribute__((target("avx512f,avx512bw")))
void transformed_half_avx512(const int16_t* values, uint8_t* out) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i limit = _mm512_set1_epi16(255);
    for (int index = 0; index < kL1 / 2; index += 32) {
        __m512i first = _mm512_loadu_si512(reinterpret_cast<const void*>(values + index));
        __m512i second = _mm512_loadu_si512(
            reinterpret_cast<const void*>(values + index + kL1 / 2));
        first = _mm512_min_epi16(_mm512_max_epi16(first, zero), limit);
        second = _mm512_min_epi16(_mm512_max_epi16(second, zero), limit);
        const __m512i product = _mm512_mullo_epi16(first, second);
        const __m512i scaled = _mm512_srli_epi16(product, 9);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + index),
                            _mm512_cvtusepi16_epi8(scaled));
    }
}
#endif

// Half of the feature-transformer output: the ClippedReLU pair product that
// feeds the first hidden layer.
void transformed_half(const int16_t* values, uint8_t* out) {
#if defined(BASYLISK_HAS_AVX2_DISPATCH)
    if (cpuHasAvx512) {
        transformed_half_avx512(values, out);
        return;
    }
    if (cpuHasAvx2) {
        transformed_half_avx2(values, out);
        return;
    }
#endif
    for (int index = 0; index < kL1 / 2; ++index) {
        const int first = std::clamp<int>(values[index], 0, 255);
        const int second = std::clamp<int>(values[index + kL1 / 2], 0, 255);
        out[index] = uint8_t((first * second) / 512);
    }
}

} // namespace

bool load_network(const std::string& filename) {
    networkLoaded = false;
    networkFile = filename;
    networkError = "not loaded";
    const std::string path = FilePath::resolve(filename);
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        networkError = "cannot open " + path;
        return false;
    }

    try {
        Network candidate;
        if (!read_network(stream, candidate, networkError)) {
            networkError += " (" + path + ")";
            return false;
        }
        network = std::move(candidate);
    } catch (const std::bad_alloc&) {
        networkError = "not enough memory to load Stockfish NNUE file " + path;
        return false;
    }

    networkFile = path;
    networkError.clear();
    networkLoaded = true;
    networkGeneration.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void unload_network() {
    networkLoaded = false;
    networkFile.clear();
    networkError = "not loaded";
    network = Network{};
    networkGeneration.fetch_add(1, std::memory_order_relaxed);
}

bool is_loaded() { return networkLoaded; }
const std::string& loaded_file() { return networkFile; }
const std::string& error() { return networkError; }

std::string status() {
    if (networkLoaded)
        return networkFile + " loaded (Stockfish K32H3 / FullThreats / PP_3Wide, 1024-32-32, 192 layer stacks)";
    return networkFile + " disabled: " + networkError;
}

void ensure(const Position& pos) {
    if (networkLoaded)
        compute(pos);
}

int evaluate(const Position& pos) {
    if (!networkLoaded)
        return 0;

    const CacheEntry& entry = compute(pos);
    const Color sideToMove = pos.side_to_move();
    uint8_t transformed[kL1];
    for (int perspectiveIndex = 0; perspectiveIndex < 2; ++perspectiveIndex) {
        const Color perspective = perspectiveIndex == 0 ? sideToMove : ~sideToMove;
        transformed_half(entry.accumulator.values[perspective],
                         transformed + (kL1 / 2) * perspectiveIndex);
    }

    const NetworkStack& stack = network.stacks[layer_stack(pos)];
    return propagate(stack, transformed);
}

} // namespace NNUE::Stockfish2026
