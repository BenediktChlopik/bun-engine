// bun-engine - how often every routed expert was chosen (bun-engine-server / bun-engine --expert-counts FILE). With one board only
// a part of the experts fits; "scripts/bantam.sh board pack" gives it the ones that this PC's texts use most.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "bun_engine/config.hpp"

namespace bun_engine {

struct ExpertCounts {
    using Table = std::array<std::array<uint64_t, cfg::N_EXPERTS>, cfg::N_LAYERS>;
    Table prompt{}, answer{};  // chunks of a prompt | single tokens and checked guesses
    uint64_t prompt_tokens = 0, answer_tokens = 0;

    // Adds the counts of a file written by save(); false: no such file. Throws std::runtime_error if it is broken.
    bool load(const std::filesystem::path& p);
    // Written in the format of the packer's ranking file (load_hotness): there every layer counts the same, and a long prompt does
    // not outweigh the answers. The plain counts are in the file as well.
    void save(const std::filesystem::path& p) const;
};

}  // namespace bun_engine
