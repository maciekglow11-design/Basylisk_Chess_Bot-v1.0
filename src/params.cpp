// params.cpp (opcjonalnie) – wczytywanie z pliku .params
#include "params.h"
#include <fstream>
#include <string>

void load_params(const std::string& file) {
    std::ifstream f(file);
    if (!f) return;
    std::string key;
    while (f >> key) {
        if      (key == "rfp_margin")        f >> P.rfp_margin;
        else if (key == "nmp_base_r")        f >> P.nmp_base_r;
        else if (key == "nmp_depth_div")     f >> P.nmp_depth_div;
        else if (key == "lmr_base")          f >> P.lmr_base;
        else if (key == "lmr_depth_step")    f >> P.lmr_depth_step;
        else if (key == "lmr_log_div")       f >> P.lmr_log_div;
        else if (key == "futility_base")     f >> P.futility_base;
        else if (key == "futility_mult")     f >> P.futility_mult;
        else if (key == "lmp_base")          f >> P.lmp_base;
        else if (key == "aspiration_window") f >> P.aspiration_window;
        else if (key == "see_capture_thr")   f >> P.see_capture_thr;
    }
}