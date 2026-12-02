#include "uci.h"

#include "book.h"
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "tbprobe.h"
#include <charconv>
#include <iostream>
#include <new>
#include <sstream>
#include <string>
#include <thread>

// Zadeklarowane w search.cpp: limit liczby bierek dla probe Syzygy.
extern int TBCardinality;

namespace {

void print_line(const std::string& line) {
    std::lock_guard<std::mutex> lock(UCIOutputMutex);
    std::cout << line << std::endl;
}

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos)
        return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

bool parse_int(const std::string& text, int& value) {
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto result = std::from_chars(begin, end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

int promotion_code(char c) {
    switch (c) {
        case 'q': return 1;
        case 'r': return 2;
        case 'b': return 3;
        case 'n': return 4;
        default: return 0;
    }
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

void stop_and_join(Search& search, std::thread& worker) {
    if (worker.joinable()) {
        search.stop();
        worker.join();
    }
}

}

void UCI::loop() {
    init_zobrist();
    Position position;
    Search search;
    search.init();
    NNUE::load_network("eval.nnue");
    Book::load("book.bin");
    std::thread worker;
    int threads = 1;
    std::string line;

    while (std::getline(std::cin, line)) {
        std::istringstream input(line);
        std::string command;
        input >> command;

        if (command == "uci") {
            print_line("id name Basylisk 2.0");
            print_line("id author maciekglow11-design");
            print_line("option name Hash type spin default 256 min 1 max 4096");
            print_line("option name Threads type spin default 1 min 1 max 32");
            print_line("option name EvalFile type string default eval.nnue");
            print_line("option name BookFile type string default book.bin");
            print_line("option name OwnBook type check default true");
            print_line("option name SyzygyPath type string default <empty>");
            print_line("option name SyzygyProbeLimit type spin default 7 min 0 max 7");
            print_line("option name Style type spin default 40 min 0 max 100");
            print_line("option name StyleMode type spin default 0 min 0 max 4");
            print_line("option name Waypoints type spin default 40 min 0 max 100");
            print_line("option name Entropy type spin default 50 min 0 max 100");
            print_line("option name OCDSDelta type spin default 50 min 0 max 200");
            print_line("option name OCDSMinDepth type spin default 8 min 1 max 64");
            print_line("option name OCDSVerify type spin default 50 min 10 max 100");
            print_line("option name OCDSMaxMoves type spin default 6 min 1 max 12");
            print_line("info string NNUE " + NNUE::status());
            print_line("info string Book " + Book::status());
            print_line("info string Hybrid style " + std::to_string(Strategy.styleStrength)
                       + " waypoints " + std::to_string(Strategy.waypointStrength)
                       + " entropy " + std::to_string(Strategy.entropyStrength)
                       + " ocds " + std::to_string(Strategy.ocdsDelta));
            print_line("uciok");
        } else if (command == "isready") {
            print_line("readyok");
        } else if (command == "ucinewgame") {
            stop_and_join(search, worker);
            TT.clear();
            search.clear();
            position.set_startpos();
        } else if (command == "setoption") {
            stop_and_join(search, worker);
            const auto name_pos = line.find("name ");
            const auto value_pos = line.find(" value ", name_pos == std::string::npos ? 0 : name_pos + 5);
            if (name_pos == std::string::npos) {
                print_line("info string Invalid setoption command");
                continue;
            }
            const std::string name = trim(line.substr(
                name_pos + 5, value_pos == std::string::npos ? std::string::npos
                                                              : value_pos - (name_pos + 5)));
            const std::string value = value_pos == std::string::npos
                ? std::string{} : trim(line.substr(value_pos + 7));

            if (name == "Hash") {
                int megabytes = 0;
                if (!parse_int(value, megabytes) || megabytes < 1 || megabytes > 4096) {
                    print_line("info string Hash must be between 1 and 4096 MB");
                    continue;
                }
                try {
                    TT.resize(static_cast<size_t>(megabytes));
                } catch (const std::bad_alloc&) {
                    print_line("info string Unable to allocate the requested hash table");
                }
            } else if (name == "Threads") {
                int count = 0;
                if (!parse_int(value, count) || count < 1 || count > 32) {
                    print_line("info string Threads must be between 1 and 32");
                    continue;
                }
                threads = count;
            } else if (name == "EvalFile") {
                NNUE::load_network(value);
                print_line("info string NNUE " + NNUE::status());
            } else if (name == "BookFile") {
                Book::load(value);
                print_line("info string Book " + Book::status());
            } else if (name == "OwnBook") {
                Book::set_enabled(value == "true");
            } else if (name == "SyzygyPath") {
                Tablebases::init(value);
                if (Tablebases::available())
                    print_line("info string Syzygy ready, up to "
                               + std::to_string(Tablebases::max_cardinality()) + " pieces");
                else
                    print_line("info string Syzygy unavailable: no tablebases found");
            } else if (name == "SyzygyProbeLimit") {

                int limit = 0;
                if (parse_int(value, limit) && limit >= 0 && limit <= 7)
                    TBCardinality = limit;
            } else if (name == "Style" || name == "Waypoints" || name == "Entropy") {
                int percent = 0;
                if (parse_int(value, percent) && percent >= 0 && percent <= 100) {
                    if (name == "Style") Strategy.styleStrength = percent;
                    else if (name == "Waypoints") Strategy.waypointStrength = percent;
                    else Strategy.entropyStrength = percent;
                }
            } else if (name == "StyleMode") {
                int mode = 0;
                if (parse_int(value, mode) && mode >= 0 && mode <= 4)
                    Strategy.styleMode = mode;
            } else if (name == "OCDSDelta") {
                int delta = 0;
                if (parse_int(value, delta) && delta >= 0 && delta <= 200)
                    Strategy.ocdsDelta = delta;
            } else if (name == "OCDSMinDepth") {
                int depth = 0;
                if (parse_int(value, depth) && depth >= 1 && depth <= 64)
                    Strategy.ocdsMinDepth = depth;
            } else if (name == "OCDSVerify") {
                int percent = 0;
                if (parse_int(value, percent) && percent >= 10 && percent <= 100)
                    Strategy.ocdsVerifyPct = percent;
            } else if (name == "OCDSMaxMoves") {
                int count = 0;
                if (parse_int(value, count) && count >= 1 && count <= 12)
                    Strategy.ocdsMaxMoves = count;
            }
        } else if (command == "evalcheck") {
            // Tymczasowy test: ocena inkrementalna vs liczba od zera.
            Position seq = position;
            unsigned seed = 12345;
            int bad = 0;
            for (int i = 0; i < 400; ++i) {
                const int incremental = Eval::evaluate(seq);
                Position fresh;
                fresh.set_fen(seq.fen());
                const int fromScratch = Eval::evaluate(fresh);
                if (incremental != fromScratch) {
                    print_line("info string MISMATCH ply " + std::to_string(i) + " inc "
                               + std::to_string(incremental) + " full "
                               + std::to_string(fromScratch) + " fen " + seq.fen());
                    ++bad;
                }
                Move legal[MAX_MOVES];
                const int n = MoveGen::generate_legal(seq, legal);
                if (n == 0) break;
                seed = seed * 1103515245u + 12345u;
                seq.make_move(legal[(seed >> 16) % unsigned(n)]);
            }
            print_line("info string evalcheck mismatches: " + std::to_string(bad));
        } else if (command == "eval") {
            print_line("info string NNUE evaluation: " + std::to_string(Eval::evaluate(position))
                       + " cp (side to move)");
        } else if (command == "strategy") {
            search.describe_strategy(position);
        } else if (command == "position") {
            stop_and_join(search, worker);
            if (!handle_position(line, position))
                print_line("info string Invalid position command; position was not changed");
        } else if (command == "go") {
            stop_and_join(search, worker);
            SearchLimits limits;
            std::string token;
            while (input >> token) {
                int* target = nullptr;
                if (token == "movetime") target = &limits.movetime;
                else if (token == "depth") target = &limits.depth;
                else if (token == "wtime") target = &limits.wtime;
                else if (token == "btime") target = &limits.btime;
                else if (token == "winc") target = &limits.winc;
                else if (token == "binc") target = &limits.binc;
                else if (token == "movestogo") target = &limits.movestogo;
                else if (token == "infinite") limits.infinite = true;
                else if (token == "ponder") limits.ponder = true;
                else if (token == "nodes") {
                    std::string value;
                    uint64_t nodeLimit = 0;
                    if (!(input >> value)) {
                        print_line("info string Invalid go nodes limit");
                        continue;
                    }
                    const auto parsed = std::from_chars(value.data(), value.data() + value.size(),
                                                        nodeLimit);
                    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()
                        || nodeLimit == 0) {
                        print_line("info string Invalid go nodes limit");
                        continue;
                    }
                    limits.nodes = nodeLimit;
                }
                if (target) {
                    if (!(input >> *target) || *target < 0) {
                        *target = 0;
                        print_line("info string Invalid go limit");
                    }
                }

            }

            worker = std::thread([&search, &position, limits, threads]() {
                search.go(position, limits, threads);
                const Move best = search.best_move();
                print_line("bestmove " + (best ? move_to_uci(best) : std::string("0000")));
            });
        } else if (command == "ponderhit") {
            search.ponderhit();
        } else if (command == "stop") {
            stop_and_join(search, worker);

        } else if (command == "quit") {
            stop_and_join(search, worker);
            break;
        }
    }

    stop_and_join(search, worker);
}

bool UCI::handle_position(const std::string& line, Position& position) {
    std::istringstream input(line);
    std::string command, mode;
    if (!(input >> command >> mode) || command != "position")
        return false;

    Position candidate = position;
    if (mode == "startpos") {
        candidate.set_startpos();
    } else if (mode == "fen") {
        std::string fen;
        for (int i = 0; i < 6; ++i) {
            std::string field;
            if (!(input >> field))
                return false;
            if (!fen.empty()) fen += ' ';
            fen += field;
        }
        if (!candidate.set_fen(fen))
            return false;
    } else {
        return false;
    }

    std::string token;
    if (input >> token) {
        if (token != "moves")
            return false;
        std::string text;
        while (input >> text) {
            if (text.size() != 4 && text.size() != 5)
                return false;
            if (text[0] < 'a' || text[0] > 'h' || text[2] < 'a' || text[2] > 'h'
                || text[1] < '1' || text[1] > '8' || text[3] < '1' || text[3] > '8')
                return false;
            const Square from = Square((text[1] - '1') * 8 + text[0] - 'a');
            const Square to = Square((text[3] - '1') * 8 + text[2] - 'a');
            const int promo = text.size() == 5 ? promotion_code(text[4]) : 0;
            if (text.size() == 5 && promo == 0)
                return false;

            Move legal[MAX_MOVES];
            const int count = MoveGen::generate_legal(candidate, legal);
            Move matched = MOVE_NONE;
            for (int i = 0; i < count; ++i) {
                if (legal[i].from() == from && legal[i].to() == to
                    && legal[i].promo() == promo) {
                    matched = legal[i];
                    break;
                }
            }
            if (!matched)
                return false;
            candidate.make_move(matched);
        }
    }

    position = candidate;
    return true;
}
