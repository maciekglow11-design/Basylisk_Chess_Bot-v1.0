// perft.h
#pragma once
#include "position.h"

uint64_t perft(Position& pos, int depth);
void run_perft_suite();