#include "bun_engine/expert_counts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "bun_engine/json_lite.hpp"

namespace bun_engine {
namespace {

uint64_t sum(const std::array<uint64_t, cfg::N_EXPERTS>& row) {
    uint64_t s = 0;
    for (const uint64_t x : row) s += x;
    return s;
}

std::string text(const ExpertCounts::Table& t) {
    std::string s = "[";
    for (size_t l = 0; l < t.size(); ++l) {
        s += l ? ",\n[" : "[";
        for (size_t e = 0; e < t[l].size(); ++e) s += (e ? "," : "") + std::to_string(t[l][e]);
        s += "]";
    }
    return s + "]";
}

}  // namespace

bool ExpertCounts::load(const std::filesystem::path& p) {
    if (!std::filesystem::exists(p)) return false;
    const json::Value j = json::parse_file(p);
    const auto add = [&](const char* name, Table& t) {
        const json::Value* c = j.get("plain");
        const json::Value* v = c ? c->get(name) : nullptr;
        if (!v || !v->is_arr() || v->arr().size() != t.size()) throw std::runtime_error(p.string() + ": no expert counts in this file");
        for (size_t l = 0; l < t.size(); ++l) {
            const auto& row = v->arr()[l].arr();
            if (row.size() != t[l].size()) throw std::runtime_error(p.string() + ": wrong number of experts");
            for (size_t e = 0; e < t[l].size(); ++e) t[l][e] += static_cast<uint64_t>(row[e].num());
        }
    };
    add("prompt", prompt);
    add("answer", answer);
    if (const json::Value* t = j.get("totals")) {
        if (const json::Value* x = t->get("prefill_tokens")) prompt_tokens += static_cast<uint64_t>(x->num());
        if (const json::Value* x = t->get("decode_tokens")) answer_tokens += static_cast<uint64_t>(x->num());
    }
    return true;
}

void ExpertCounts::save(const std::filesystem::path& p) const {
    Table a{}, b{}, all{};
    for (size_t l = 0; l < a.size(); ++l) {
        // every layer: 10^9 in total. At most half of it from prompts, all of it where nothing was answered yet; a prompt's last layer
        // is computed for one token only, so that layer goes by the answers
        const auto np = static_cast<double>(sum(prompt[l])), na = static_cast<double>(sum(answer[l]));
        const double from_prompt = na == 0 ? 1.0 : std::min(0.5, np / (np + na));
        for (size_t e = 0; e < a[l].size(); ++e) {
            if (np > 0) a[l][e] = static_cast<uint64_t>(std::llround(1e9 * from_prompt * static_cast<double>(prompt[l][e]) / np));
            if (na > 0) b[l][e] = static_cast<uint64_t>(std::llround(1e9 * (1 - from_prompt) * static_cast<double>(answer[l][e]) / na));
            all[l][e] = a[l][e] + b[l][e];
        }
    }
    const std::filesystem::path tmp = p.string() + ".tmp";
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::FILE* f = std::fopen(tmp.string().c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp.string());
    const std::string s = "{\"note\":\"how often each expert was chosen on this PC (--expert-counts)\",\"totals\":{\"prefill_tokens\":" + std::to_string(prompt_tokens) +
                          ",\"decode_tokens\":" + std::to_string(answer_tokens) + "},\n\"counts\":{\"prefill\":" + text(a) + ",\n\"decode\":" + text(b) + ",\n\"total\":" + text(all) +
                          "},\n\"plain\":{\"prompt\":" + text(prompt) + ",\n\"answer\":" + text(answer) + "}}\n";
    const bool ok = std::fwrite(s.data(), 1, s.size(), f) == s.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("cannot write " + tmp.string());
    std::filesystem::rename(tmp, p);
}

}  // namespace bun_engine
