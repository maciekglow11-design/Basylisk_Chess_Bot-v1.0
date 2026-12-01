#include "bitboard.h"
#include "eval.h"
#include "perft.h"
#include "uci.h"
#include <string>

#if defined(__GLIBC__)
#include <pthread.h>
#endif

namespace {

void configure_worker_stack() {
#if defined(__GLIBC__)
    // Deep search paths can exceed glibc's default worker-thread stack.
    pthread_attr_t attributes;
    if (pthread_attr_init(&attributes) != 0)
        return;
    if (pthread_attr_setstacksize(&attributes, 16u * 1024u * 1024u) == 0)
        pthread_setattr_default_np(&attributes);
    pthread_attr_destroy(&attributes);
#endif
}

}

int main(int argc, char** argv) {
    configure_worker_stack();
    Bitboards::init();
    Eval::init();
    if (argc > 1 && std::string(argv[1]) == "--perft") {
        run_perft_suite();
        return 0;
    }
    UCI::loop();
    return 0;
}
