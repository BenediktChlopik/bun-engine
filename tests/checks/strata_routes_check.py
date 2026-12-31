#!/usr/bin/env python3
"""patches/strata/11 (the fused prompt layers' routed ids for the expert cache's warm-up) on the CPU: the header of the patch,
with plain memory standing in for the page-locked buffer. Needs a C++ compiler; no GPU, no model, no network.
It does not run the engine: what the patch does in prefill.cpp is not checked here."""
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = "engine/include/strata/prefill/pending_routes.hpp"
PROGRAM = r"""
#include "strata/prefill/pending_routes.hpp"
#include <cstdio>
#include <utility>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using strata::prefill::fused_routes_wanted;
    CHECK(fused_routes_wanted("1"));
    CHECK(!fused_routes_wanted(nullptr) && !fused_routes_wanted("") && !fused_routes_wanted("0") && !fused_routes_wanted("10"));

    strata::prefill::PendingRoutes p;
    CHECK(!p.fits(0) && !p.fits(1));   // no buffer (not allocated, or the allocation failed): nothing is copied

    std::vector<int32_t> host(10, -7);
    p.ids = host.data();
    p.cap = host.size();
    using Got = std::vector<std::pair<int64_t, std::vector<int32_t>>>;
    Got got;
    auto sink = [&](int64_t layer, const int32_t* ids, int64_t n) { got.push_back({layer, std::vector<int32_t>(ids, ids + n)}); };
    auto copy = [&](int64_t layer, const std::vector<int32_t>& ids) {   // what the engine does: fits, add, copy
        if (!p.fits(ids.size())) return false;
        int32_t* to = p.add(layer, ids.size());
        for (size_t i = 0; i < ids.size(); ++i) to[i] = ids[i];
        return true;
    };

    CHECK(copy(0, {1, 2, 3, -1}));
    CHECK(copy(3, {4, 5, 6, 7}));
    CHECK(!copy(4, {8, 9, 10}));   // no room: left out, nothing is written past the end
    CHECK(copy(5, {11, 12}));      // a smaller chunk still fits
    CHECK(!copy(6, {13}));
    CHECK(got.empty());            // nothing is handed over before the caller has waited
    p.hand_over(sink);
    CHECK((got == Got{{0, {1, 2, 3, -1}}, {3, {4, 5, 6, 7}}, {5, {11, 12}}}));
    p.hand_over(sink);             // only once
    CHECK(got.size() == 3 && p.used == 0 && p.fits(10) && !p.fits(11));

    got.clear();
    CHECK(copy(1, {1}));
    p.drop();                      // a read that stopped: the next one does not see its ids
    p.hand_over(sink);
    CHECK(got.empty() && p.fits(10));
    return 0;
}
"""


def main():
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        print("[SKIP] strata_routes: needs a C++ compiler")
        return 0
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["git", "init", "-q", d], check=True)
        subprocess.run(["git", "-C", d, "apply", "--include=" + HEADER,
                        os.path.join(ROOT, "patches/strata/11-fused-prompt-routes.patch")], check=True)
        source, program = os.path.join(d, "check.cpp"), os.path.join(d, "check")
        with open(source, "w") as f:
            f.write(PROGRAM)
        subprocess.run([cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", os.path.join(d, "engine/include"), source, "-o", program], check=True)
        ok = subprocess.run([program], timeout=60).returncode == 0
    print("[%s] strata_routes" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
