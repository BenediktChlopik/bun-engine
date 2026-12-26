// A board that overheats or does not answer is not used again: FpgaRing starts no work and hands out no result (work package 096 of
// docs/agent-tasks.md). Mock boards only.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "bun_engine/fpga_transport.hpp"

using namespace bun_engine::fpga;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failed;
}

// what one batch of one no-op throws, "" if it runs
std::string nop(FpgaRing& r) {
    try {
        r.run1(TfFpgaDesc{});
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

void env(const char* value) {
#ifdef _WIN32
    _putenv_s("BUN_ENGINE_TEMP_LIMIT", value ? value : "");
#else
    if (value) setenv("BUN_ENGINE_TEMP_LIMIT", value, 1);
    else unsetenv("BUN_ENGINE_TEMP_LIMIT");
#endif
}

}  // namespace

int main() {
    env(nullptr);
    RingConfig rc;
    rc.temp_every_s = 0;  // read the sensor every time
    {
        MockFpgaTransport t;
        t.open();
        FpgaRing r;
        r.open(t, rc);
        check(nop(r).empty(), "47 C: runs (default limit 90 C)");
        t.set_temp_c(95);
        const std::string e = nop(r);
        check(has(e, "temperature") && has(e, "90.0"), "95 C: no work starts: " + e);
        t.set_temp_c(47);
        check(nop(r) == e && r.fault() == e, "cooled down: still stopped");
        r.open(t, rc);
        check(nop(r).empty(), "opened again: runs");
        t.set_temp_c(1000);  // all ones: a board that dropped off the bus
        check(has(nop(r), "no longer answers"), "a sensor that reads all ones stops too");
    }
    {  // the die gets hot while a batch runs: its results are not handed out
        MockOptions mo;
        mo.hot_after = 1;  // from the second descriptor on
        MockFpgaTransport t(mo);
        t.open();
        FpgaRing r;
        r.open(t, rc);
        check(nop(r).empty(), "first batch runs");
        r.enqueue(TfFpgaDesc{});
        const RingTicket tk = r.doorbell();
        std::string e;
        try {
            r.wait(tk);
        } catch (const std::exception& x) {
            e = x.what();
        }
        check(has(e, "temperature"), "hot at the end of a batch: " + e);
    }
    {  // a board that does not answer
        RingConfig quick = rc;
        quick.timeout_s = 0.2;
        MockFpgaTransport t;
        t.open();
        FpgaRing r;
        r.open(t, quick);
        t.write32(reg::kRingCtrl, 0);  // it takes no more descriptors
        const std::string e = nop(r);
        check(has(e, "timeout"), "no answer: " + e);
        t.write32(reg::kRingCtrl, 1);
        check(nop(r) == e, "it answers again: still stopped, its pinned memory may be stale");
    }
    {
        MockFpgaTransport t;
        t.open();
        FpgaRing r;
        t.set_temp_c(120);
        env("0");
        r.open(t, rc);
        check(nop(r).empty(), "BUN_ENGINE_TEMP_LIMIT=0: no limit");
        env("40");
        t.set_temp_c(47);
        r.open(t, rc);
        check(has(nop(r), "40.0"), "BUN_ENGINE_TEMP_LIMIT=40 stops at 47 C");
        env("warm");
        bool refused = false;
        try {
            r.open(t, rc);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        check(refused, "BUN_ENGINE_TEMP_LIMIT=warm is refused");
        env(nullptr);
    }
    std::printf("%d failed\n", failed);
    return failed ? 1 : 0;
}
