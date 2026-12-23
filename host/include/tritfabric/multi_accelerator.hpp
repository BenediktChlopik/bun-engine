// TritFabric — N accelerator cards behind one AcceleratorBackend (multi-card tensor parallelism).
//
// The engine keeps its single-device contract: per matrix one host slice [host_begin, host_end) and one device range
// [dev_begin, dev_end). MultiAcceleratorBackend presents the UNION of its cards' ranges as that device range and
// cuts every submitted descriptor back into one descriptor per card. The cards' DDR4 maps are planned with
// PlanOptions::shard_index / shard_count (fpga_packer.hpp), so card i owns the i-th consecutive slice of every
// matrix's device rows and every N-th hot expert; each output row and each expert is computed on exactly one card,
// and the host still sums experts in router order, so results stay bit-identical to the host-only kernels.
//
//   host rows | card 0 rows | card 1 rows | card 2 rows        (one matrix; M-D = host_end ... M)
//
// Cards run concurrently: submit() hands every card its slice, kick() rings every doorbell, wait() collects all.
// The cards are not owned; they must outlive this object.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tritfabric/fpga_device_iface.hpp"

namespace tritfabric::accel {

class MultiAcceleratorBackend final : public AcceleratorBackend {
public:
    explicit MultiAcceleratorBackend(std::vector<AcceleratorBackend*> cards);
    const char* name() const noexcept override { return name_.c_str(); }
    int n_cards() const noexcept { return static_cast<int>(cards_.size()); }
    AcceleratorBackend& card(int i) { return *cards_[static_cast<size_t>(i)]; }

    RowSplit plan_rows(const char* name, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) override;
    void submit(const MatmulDescriptor* descs, int n) override;
    void kick() override;
    void wait() override;

    bool supports_moe_offload() const noexcept override;
    int submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, uint8_t* on_dev,
                               float* slot_out) override;
    void wait_moe_hot_experts() override;

    bool supports_tickets() const noexcept override;
    uint64_t take_ticket() override;
    void wait_ticket(uint64_t ticket) override;

    // device slice of card `card` for a planned matrix: {row_begin, row_end}, empty when the card holds none of it
    struct Part {
        int card = 0;
        int64_t row_begin = 0, row_end = 0;
    };
    const std::vector<Part>& parts(int32_t matrix_id) const;

private:
    std::vector<AcceleratorBackend*> cards_;
    std::string name_;
    std::vector<std::vector<Part>> parts_;  // by matrix id
    std::vector<MatmulDescriptor> scratch_;
    std::vector<uint8_t> on_dev_tmp_;
    std::map<uint64_t, std::vector<uint64_t>> tickets_;  // composite ticket -> per card ticket
    uint64_t next_ticket_ = 1;
};

}  // namespace tritfabric::accel
