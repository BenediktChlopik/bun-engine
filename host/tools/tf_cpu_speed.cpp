// tf_cpu_speed [THREADS [TOKENS]]: how many GB/s of Q4_K weights this CPU works through (rows that are in no cache, TOKENS at a time)
#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "tritfabric/board_host.hpp"

int main(int argc, char** argv) {
    const auto arg = [&](int i, int dflt) { return argc > i ? std::max(1, std::atoi(argv[i])) : dflt; };
    tritfabric::ThreadPool pool(tritfabric::host::pool_options(arg(1, 4)));
    std::printf("%.1f\n", tritfabric::host::measure_q4k_speed(pool, arg(2, 1)) / 1e9);
}
