#include "nnue.h"

#include "filepath.h"
#include "nnue_stockfish.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {
    namespace {

        // ---------------------------------------------------------------------------
        // Architektura sieci (format pliku 0x7AF32F20)
        //
        //   cechy: HalfKAv2_hm  ->  22528 wejść
        //   warstwa 1 (transformacja cech): 3072 neurony na perspektywę (3072x2)
        //   warstwa 2: 15 (+1 wyjście "materialne") -> aktywacje ClippedReLU i jej kwadrat
        //   warstwa 3: 32 -> 1, osiem zestawów wag wybieranych po liczbie bierek
        // ---------------------------------------------------------------------------
        constexpr int kHalf = 3072;              // szerokość akumulatora jednej perspektywy
        constexpr int kInput = 22528;            // 64 * 11 * 64 / 2 – wymiary cech
        constexpr int kTransformed = 3072;       // 2 * (kHalf / 2) – wejście pierwszej warstwy ukrytej
        constexpr int kL2 = 15;
        constexpr int kL3 = 32;
        constexpr int kStacks = 8;               // kubełki wyjściowe (po liczbie bierek)
        constexpr int kPsqtBuckets = 8;
        constexpr int kPsNb = 11 * 64;
        constexpr int kWeightScaleBits = 6;
        constexpr int kOutputScale = 16;
        constexpr uint32_t kVersion = 0x7AF32F20u;

        constexpr int kPawnValue = 208;          // jednostki wewnętrzne na pionka

        struct LayerStack {
            int32_t fc0Bias[kL2 + 1];
            int8_t fc0Weight[(kL2 + 1) * kTransformed];
            int32_t fc1Bias[kL3];
            int8_t fc1Weight[kL3 * 32];
            int32_t fc2Bias;
            int8_t fc2Weight[32];
        };

        struct Network {
            std::vector<int16_t> featureBias;    // kHalf
            std::vector<int16_t> featureWeight;  // kInput * kHalf
            std::vector<int32_t> psqtWeight;     // kPsqtBuckets * kInput (int32 w pliku)
            std::vector<LayerStack> stacks;
        };

        Network network;
        bool networkLoaded = false;
        std::string networkFile;
        std::string networkError = "not loaded";

        // ---------------------------------------------------------------------------
        // Indeksy cech HalfKAv2_hm
        // ---------------------------------------------------------------------------
        inline int king_bucket(Color perspective, Square ksq) {
            const int file = ksq & 7;
            const int rank = ksq >> 3;
            const int mirroredFile = (std::min)(file, 7 - file);
            return perspective == WHITE ? 4 * (7 - rank) + mirroredFile
                : 4 * rank + mirroredFile;
        }

        // Odbicie planszy tak, by król perspektywy stał zawsze na kolumnach e-h.
        inline int orient(Color perspective, Square ksq) {
            const int file = ksq & 7;
            if (perspective == WHITE)
                return file < 4 ? 7 : 0;
            return file < 4 ? 63 : 56;
        }

        inline int piece_square(Color perspective, Piece piece) {
            static constexpr int own[PIECE_TYPE_NB] = { 0, 128, 256, 384, 512, 640 };
            static constexpr int opp[PIECE_TYPE_NB] = { 64, 192, 320, 448, 576, 640 };
            return piece_color(piece) == perspective ? own[piece_type(piece)] : opp[piece_type(piece)];
        }

        inline int feature_index(Color perspective, Square square, Piece piece, Square kingSquare) {
            return (square ^ orient(perspective, kingSquare))
                + piece_square(perspective, piece)
                + king_bucket(perspective, kingSquare) * kPsNb;
        }

        // ---------------------------------------------------------------------------
        // Wczytywanie pliku
        // ---------------------------------------------------------------------------
        class Reader {
        public:
            explicit Reader(const std::vector<uint8_t>& data) : data(data) {}

            template <typename T>
            bool read(T& value) {
                static_assert(std::is_integral<T>::value, "only integral types");
                if (offset + sizeof(T) > data.size())
                    return false;
                using Unsigned = std::make_unsigned_t<T>;
                Unsigned raw = 0;
                for (std::size_t i = 0; i < sizeof(T); ++i)
                    raw |= Unsigned(data[offset + i]) << (8 * i);
                std::memcpy(&value, &raw, sizeof(T));
                offset += sizeof(T);
                return true;
            }

            // Tablica liczb całkowitych zapisana jako LEB128 z prefiksem "COMPRESSED_LEB128".
            template <typename T>
            bool read_leb(std::vector<T>& values, std::size_t count) {
                static const char magic[] = "COMPRESSED_LEB128";
                constexpr std::size_t magicSize = sizeof(magic) - 1;
                if (offset + magicSize + 4 > data.size())
                    return false;
                if (std::memcmp(data.data() + offset, magic, magicSize) != 0)
                    return false;
                offset += magicSize;

                uint32_t byteCount = 0;
                if (!read(byteCount))
                    return false;
                if (offset + byteCount > data.size())
                    return false;
                const std::size_t stop = offset + byteCount;

                values.resize(count);
                for (std::size_t i = 0; i < count; ++i) {
                    int64_t result = 0;
                    int shift = 0;
                    uint8_t byte = 0;
                    do {
                        if (offset >= stop)
                            return false;
                        byte = data[offset++];
                        result |= int64_t(byte & 0x7F) << shift;
                        shift += 7;
                    } while (byte & 0x80);
                    if (shift < 64 && (byte & 0x40))
                        result |= -(int64_t(1) << shift);
                    values[i] = static_cast<T>(result);
                }
                offset = stop;
                return true;
            }

            bool read_array(int8_t* out, std::size_t count) {
                if (offset + count > data.size())
                    return false;
                std::memcpy(out, data.data() + offset, count);
                offset += count;
                return true;
            }

            bool at_end() const { return offset == data.size(); }

        private:
            const std::vector<uint8_t>& data;
            std::size_t offset = 0;
        };

        bool read_file(const std::string& path, std::vector<uint8_t>& data) {
            std::ifstream file(path, std::ios::binary);
            if (!file)
                return false;
            file.seekg(0, std::ios::end);
            const std::streamoff size = file.tellg();
            if (size <= 0)
                return false;
            file.seekg(0, std::ios::beg);
            data.resize(static_cast<std::size_t>(size));
            file.read(reinterpret_cast<char*>(data.data()), size);
            return static_cast<std::streamoff>(file.gcount()) == size;
        }

        bool parse_network(const std::vector<uint8_t>& data) {
            Reader reader(data);

            uint32_t version = 0;
            uint32_t hash = 0;
            uint32_t descriptionSize = 0;
            if (!reader.read(version) || !reader.read(hash) || !reader.read(descriptionSize))
                return false;
            if (version != kVersion) {
                networkError = "unsupported .nnue version (expected 0x7AF32F20)";
                return false;
            }
            if (descriptionSize > 65536) {
                networkError = "invalid network description";
                return false;
            }
            std::vector<uint8_t> description(descriptionSize);
            if (descriptionSize && !reader.read_array(reinterpret_cast<int8_t*>(description.data()),
                descriptionSize))
                return false;

            uint32_t featureHash = 0;
            if (!reader.read(featureHash)) {
                networkError = "truncated network header";
                return false;
            }

            if (!reader.read_leb(network.featureBias, kHalf)
                || !reader.read_leb(network.featureWeight, std::size_t(kInput) * kHalf)
                || !reader.read_leb(network.psqtWeight, std::size_t(kPsqtBuckets) * kInput)) {
                networkError = "cannot decode feature transformer";
                return false;
            }

            // Trening zapisuje wagi w połowie skali używanej przez sieć.
            for (int16_t& value : network.featureBias)
                value = int16_t(value * 2);
            for (int16_t& value : network.featureWeight)
                value = int16_t(value * 2);

            network.stacks.assign(kStacks, LayerStack{});
            for (LayerStack& stack : network.stacks) {
                uint32_t stackHash = 0;
                if (!reader.read(stackHash))
                    return false;
                for (int k = 0; k <= kL2; ++k)
                    if (!reader.read(stack.fc0Bias[k]))
                        return false;
                if (!reader.read_array(stack.fc0Weight, std::size_t(kL2 + 1) * kTransformed))
                    return false;
                for (int k = 0; k < kL3; ++k)
                    if (!reader.read(stack.fc1Bias[k]))
                        return false;
                if (!reader.read_array(stack.fc1Weight, std::size_t(kL3) * 32))
                    return false;
                if (!reader.read(stack.fc2Bias))
                    return false;
                if (!reader.read_array(stack.fc2Weight, 32))
                    return false;
            }

            if (!reader.at_end()) {
                networkError = "trailing data in network file";
                return false;
            }
            return true;
        }

        // ---------------------------------------------------------------------------
        // Akumulator cech
        // ---------------------------------------------------------------------------
        struct Accumulator {
            int16_t values[COLOR_NB][kHalf];
            int32_t psqt[COLOR_NB][kPsqtBuckets];
        };

        inline void add_feature(Accumulator& acc, Color perspective, int index) {
            const int16_t* weight = network.featureWeight.data() + std::size_t(index) * kHalf;
            int16_t* values = acc.values[perspective];
            for (int i = 0; i < kHalf; ++i)
                values[i] = int16_t(values[i] + weight[i]);
            const int32_t* psqt = network.psqtWeight.data() + std::size_t(index) * kPsqtBuckets;
            for (int b = 0; b < kPsqtBuckets; ++b)
                acc.psqt[perspective][b] += psqt[b];
        }

        inline void sub_feature(Accumulator& acc, Color perspective, int index) {
            const int16_t* weight = network.featureWeight.data() + std::size_t(index) * kHalf;
            int16_t* values = acc.values[perspective];
            for (int i = 0; i < kHalf; ++i)
                values[i] = int16_t(values[i] - weight[i]);
            const int32_t* psqt = network.psqtWeight.data() + std::size_t(index) * kPsqtBuckets;
            for (int b = 0; b < kPsqtBuckets; ++b)
                acc.psqt[perspective][b] -= psqt[b];
        }

        void refresh(Accumulator& acc, const Position& pos, Color perspective) {
            std::copy(network.featureBias.begin(), network.featureBias.end(), acc.values[perspective]);
            std::fill(std::begin(acc.psqt[perspective]), std::end(acc.psqt[perspective]), 0);

            const Square kingSquare = pos.king_square(perspective);
            if (kingSquare < 0 || kingSquare >= SQUARE_NB)
                return;
            Bitboard occupied = pos.occupancy();
            while (occupied) {
                const Square square = pop_lsb(occupied);
                add_feature(acc, perspective, feature_index(perspective, square, pos.piece_on(square),
                    kingSquare));
            }
        }

        struct Change {
            Piece piece;
            Square from;
            Square to;
        };

        int build_changes(const Position& pos, Move move, Change* changes) {
            const Color us = ~pos.side_to_move();
            const Square from = move.from();
            const Square to = move.to();
            int count = 0;

            if (move.promo()) {
                changes[count++] = { make_piece(us, PAWN), from, SQ_NONE };
                changes[count++] = { make_piece(us, promotion_piece_type(move.promo())), SQ_NONE, to };
            }
            else {
                changes[count++] = { pos.piece_on(to), from, to };
            }

            const Piece captured = pos.captured();
            if (captured != NO_PIECE) {
                const Square captureSquare = move.flags() == FLAG_EN_PASSANT
                    ? Square(to + (us == WHITE ? -8 : 8)) : to;
                changes[count++] = { captured, captureSquare, SQ_NONE };
            }

            if (move.flags() == FLAG_CASTLE) {
                const bool kingside = to > from;
                changes[count++] = { make_piece(us, ROOK), Square(from + (kingside ? 3 : -4)),
                                     Square(from + (kingside ? 1 : -1)) };
            }
            return count;
        }

        void apply_delta(Accumulator& acc, const Position& pos, Move move) {
            Change changes[4];
            const int count = build_changes(pos, move, changes);

            for (Color perspective : { WHITE, BLACK }) {
                bool refreshNeeded = false;
                for (int i = 0; i < count; ++i)
                    if (piece_type(changes[i].piece) == KING
                        && piece_color(changes[i].piece) == perspective)
                        refreshNeeded = true;
                if (refreshNeeded) {
                    refresh(acc, pos, perspective);
                    continue;
                }

                const Square kingSquare = pos.king_square(perspective);
                const int orientValue = orient(perspective, kingSquare);
                const int bucketBase = king_bucket(perspective, kingSquare) * kPsNb;
                for (int i = 0; i < count; ++i) {
                    const int base = piece_square(perspective, changes[i].piece) + bucketBase;
                    if (changes[i].from != SQ_NONE)
                        sub_feature(acc, perspective, (changes[i].from ^ orientValue) + base);
                    if (changes[i].to != SQ_NONE)
                        add_feature(acc, perspective, (changes[i].to ^ orientValue) + base);
                }
            }
        }

        // Akumulator dla każdego poziomu ścieżki wyszukiwania. Wpis jest ważny tylko
        // wtedy, gdy zgadza się zarówno indeks pozycji, jak i jej klucz.
        struct CacheEntry {
            uint64_t key = 0;
            int index = -1;
            Accumulator acc;
        };

        constexpr int kCacheSize = 512;
        thread_local CacheEntry cache[kCacheSize];

        const Accumulator& compute(const Position& pos) {
            const int index = pos.state_index();
            CacheEntry& entry = cache[index & (kCacheSize - 1)];
            if (entry.index == index && entry.key == pos.key())
                return entry.acc;

            if (index > 0) {
                CacheEntry& parent = cache[(index - 1) & (kCacheSize - 1)];
                if (parent.index == index - 1 && parent.key == pos.key_at(index - 1)) {
                    entry.acc = parent.acc;
                    if (!pos.last_was_null() && pos.move_played())
                        apply_delta(entry.acc, pos, pos.move_played());
                    entry.index = index;
                    entry.key = pos.key();
                    return entry.acc;
                }
            }

            refresh(entry.acc, pos, WHITE);
            refresh(entry.acc, pos, BLACK);
            entry.index = index;
            entry.key = pos.key();
            return entry.acc;
        }

        // ---------------------------------------------------------------------------
        // Warstwy
        // ---------------------------------------------------------------------------
#if defined(__AVX512VNNI__)
        inline int32_t dot_i8_u8_avx512(const int8_t* weights, const uint8_t* input, int count) {
            __m512i sum = _mm512_setzero_si512();
            for (int i = 0; i < count; i += 64) {
                const __m512i w = _mm512_loadu_si512(reinterpret_cast<const void*>(weights + i));
                const __m512i x = _mm512_loadu_si512(reinterpret_cast<const void*>(input + i));
                sum = _mm512_dpbusd_epi32(sum, x, w);
            }
            return _mm512_reduce_add_epi32(sum);
        }
#endif

#if defined(__AVX2__)
        inline int32_t dot_i8_u8_avx2(const int8_t* weights, const uint8_t* input, int count) {
            __m256i sum = _mm256_setzero_si256();
            const __m256i ones = _mm256_set1_epi16(1);
            for (int i = 0; i < count; i += 32) {
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weights + i));
                const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + i));
                const __m256i pairs = _mm256_maddubs_epi16(x, w);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones));
            }
            __m128i value = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
            value = _mm_hadd_epi32(value, value);
            value = _mm_hadd_epi32(value, value);
            return _mm_cvtsi128_si32(value);
        }
#endif

        inline int32_t dot_i8_u8(const int8_t* weights, const uint8_t* input, int count) {
#if defined(__AVX512VNNI__)
            if (count % 64 == 0)
                return dot_i8_u8_avx512(weights, input, count);
#endif
#if defined(__AVX2__)
            return dot_i8_u8_avx2(weights, input, count);
#else
            int32_t sum = 0;
            for (int i = 0; i < count; ++i)
                sum += int32_t(weights[i]) * int32_t(input[i]);
            return sum;
#endif
        }

        int non_pawn_material(const Position& pos) {
            return 781 * popcount(pos.pieces(KNIGHT)) + 825 * popcount(pos.pieces(BISHOP))
                + 1276 * popcount(pos.pieces(ROOK)) + 2538 * popcount(pos.pieces(QUEEN));
        }

    } // namespace

    bool load_network(const std::string& filename) {
        networkLoaded = false;
        networkFile = filename;
        networkError = "not loaded";

        const std::string path = FilePath::resolve(filename);
        std::ifstream versionStream(path, std::ios::binary);
        uint8_t versionBytes[4]{};
        versionStream.read(reinterpret_cast<char*>(versionBytes), sizeof(versionBytes));
        const uint32_t version = uint32_t(versionBytes[0])
            | (uint32_t(versionBytes[1]) << 8) | (uint32_t(versionBytes[2]) << 16)
            | (uint32_t(versionBytes[3]) << 24);
        if (version == Stockfish2026::kFileVersion) {
            Stockfish2026::unload_network();
            if (!Stockfish2026::load_network(filename)) {
                networkError = Stockfish2026::error();
                return false;
            }
            networkFile = Stockfish2026::loaded_file();
            networkError.clear();
            return true;
        }

        Stockfish2026::unload_network();
        std::vector<uint8_t> data;
        if (!read_file(path, data)) {
            networkError = "cannot open " + path;
            return false;
        }
        if (!parse_network(data)) {
            if (networkError == "not loaded")
                networkError = "invalid network file " + path;
            return false;
        }

        networkFile = path;
        networkLoaded = true;
        networkError.clear();
        return true;
    }

    bool is_loaded() { return networkLoaded || Stockfish2026::is_loaded(); }

    void ensure(const Position& pos) {
        if (Stockfish2026::is_loaded())
            Stockfish2026::ensure(pos);
        else if (networkLoaded)
            compute(pos);
    }

    const std::string& loaded_file() {
        return Stockfish2026::is_loaded() ? Stockfish2026::loaded_file() : networkFile;
    }

    std::string status() {
        if (Stockfish2026::is_loaded())
            return Stockfish2026::status();
        if (networkLoaded)
            return networkFile + " loaded (HalfKAv2_hm 3072x2-15-32, 8 buckets)";
        return networkFile + " disabled: " + networkError;
    }

    int evaluate(const Position& pos) {
        if (Stockfish2026::is_loaded())
            // Stockfish NNUE uses 208 internal units per pawn; search uses 100 cp.
            return Stockfish2026::evaluate(pos) * 100 / kPawnValue;
        if (!networkLoaded)
            return 0;

        const Accumulator& acc = compute(pos);
        const Color side = pos.side_to_move();
        const int bucket = std::clamp((popcount(pos.occupancy()) - 1) / 4, 0, kStacks - 1);

        uint8_t transformed[kTransformed];
        for (int p = 0; p < 2; ++p) {
            const Color perspective = p == 0 ? side : ~side;
            const int offset = (kHalf / 2) * p;
            const int16_t* values = acc.values[perspective];
            for (int j = 0; j < kHalf / 2; ++j) {
                const int a = std::clamp<int>(values[j], 0, 254);
                const int b = std::clamp<int>(values[j + kHalf / 2], 0, 254);
                transformed[offset + j] = uint8_t((a * b) / 512);
            }
        }

        const LayerStack& stack = network.stacks[bucket];
        int32_t fc0[kL2 + 1];
        for (int k = 0; k <= kL2; ++k)
            fc0[k] = stack.fc0Bias[k]
            + dot_i8_u8(stack.fc0Weight + std::size_t(k) * kTransformed, transformed,
                kTransformed);

        uint8_t hidden[32] = {};
        for (int k = 0; k < kL2; ++k) {
            const long long squared = static_cast<long long>(fc0[k]) * fc0[k];
            hidden[k] = uint8_t(std::min<long long>(127, squared >> (2 * kWeightScaleBits + 7)));
            hidden[kL2 + k] = uint8_t(std::clamp(fc0[k] >> kWeightScaleBits, 0, 127));
        }

        int32_t fc1[kL3];
        for (int k = 0; k < kL3; ++k)
            fc1[k] = stack.fc1Bias[k] + dot_i8_u8(stack.fc1Weight + std::size_t(k) * 32, hidden, 32);

        uint8_t activated[kL3];
        for (int k = 0; k < kL3; ++k)
            activated[k] = uint8_t(std::clamp(fc1[k] >> kWeightScaleBits, 0, 127));

        const int32_t output = stack.fc2Bias + dot_i8_u8(stack.fc2Weight, activated, kL3);

        // Wyjście "materialne" z warstwy pierwszej, przeskalowane do jednostek wyjścia.
        const int32_t materialist =
            fc0[kL2] * (600 * kOutputScale) / (127 * (1 << kWeightScaleBits));

        const int32_t positional = (output + materialist) / kOutputScale;
        const int32_t psqt = (acc.psqt[side][bucket] - acc.psqt[~side][bucket]) / 2 / kOutputScale;

        int value = (125 * psqt + 131 * positional) / 128;

        // Kompleksowość pozycji: korekta oceny sieci.
        const int complexity = std::abs(psqt - positional);
        value -= value * complexity / 18000;

        const int material = 535 * popcount(pos.pieces(PAWN)) + non_pawn_material(pos);
        value = value * (77777 + material) / 77777;

        // Wygaśnięcie oceny przy zbliżającym się remisie (reguła 50 posunięć).
        value -= value * pos.halfmove_clock() / 212;
        value = std::clamp(value, -20000, 20000);

        return value * 100 / kPawnValue;
    }

} // namespace NNUE
