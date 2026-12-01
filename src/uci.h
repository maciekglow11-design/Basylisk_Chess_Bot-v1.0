#pragma once
#include "search.h"

namespace UCI {
    void loop();
    bool handle_position(const std::string& line, Position& pos);
}