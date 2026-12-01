// params.h
#pragma once

// Parametry do strojenia metodą SPSA – wczytaj z pliku lub użyj domyślnych.
struct TunableParams {
    int rfp_margin        = 80;   // Reverse Futility
    int nmp_base_r        = 3;    // Null Move
    int nmp_depth_div     = 6;
    int lmr_base          = 1;
    int lmr_depth_step    = 1;
    int lmr_log_div       = 2;    // do log(d)*log(m)
    int futility_base     = 100;
    int futility_mult     = 80;
    int lmp_base          = 4;
    int aspiration_window = 30;
    int see_capture_thr   = 0;
};

inline TunableParams P;