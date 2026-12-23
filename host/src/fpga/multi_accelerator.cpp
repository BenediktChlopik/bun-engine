#include "tritfabric/multi_accelerator.hpp"

#include <algorithm>
#include <stdexcept>

namespace tritfabric::accel {

MultiAcceleratorBackend::MultiAcceleratorBackend(std::vector<AcceleratorBackend*> cards) : cards_(std::move(cards)) {
    if (cards_.empty()) throw std::invalid_argument("MultiAcceleratorBackend: no cards");
    for (const AcceleratorBackend* c : cards_)
        if (!c) throw std::invalid_argument("MultiAcceleratorBackend: null card");
    name_ = "multi(" + std::to_string(cards_.size()) + " x " + cards_[0]->name() + ")";
}

const std::vector<MultiAcceleratorBackend::Part>& MultiAcceleratorBackend::parts(int32_t matrix_id) const {
    static const std::vector<Part> none;
    return matrix_id >= 0 && static_cast<size_t>(matrix_id) < parts_.size() ? parts_[static_cast<size_t>(matrix_id)] : none;
}

RowSplit MultiAcceleratorBackend::plan_rows(const char* nm, int32_t matrix_id, GgmlType type, int64_t n_rows, int64_t n_in) {
    if (matrix_id < 0) throw std::invalid_argument("MultiAcceleratorBackend::plan_rows: bad matrix id");
    if (parts_.size() <= static_cast<size_t>(matrix_id)) parts_.resize(static_cast<size_t>(matrix_id) + 1);
    std::vector<Part>& ps = parts_[static_cast<size_t>(matrix_id)];
    ps.clear();
    RowSplit host_all{0, n_rows, n_rows, n_rows};
    bool have = false;
    int64_t hb = 0, he = 0, db = 0, de = 0;
    for (int i = 0; i < n_cards(); ++i) {
        const RowSplit s = cards_[static_cast<size_t>(i)]->plan_rows(nm, matrix_id, type, n_rows, n_in);  // every card sees every matrix
        if (!s.device_owns_rows()) continue;                                                              // this card holds none of its rows
        if (!have) {
            hb = s.host_begin, he = s.host_end, db = s.dev_begin, de = s.dev_end;
            have = true;
        } else {
            if (s.host_begin != hb || s.host_end != he)
                throw std::logic_error(std::string("MultiAcceleratorBackend: cards disagree on the host rows of ") + nm);
            if (s.dev_begin != de)
                throw std::logic_error(std::string("MultiAcceleratorBackend: card slices of ") + nm + " are not consecutive (map shards mismatch?)");
            de = s.dev_end;
        }
        ps.push_back(Part{i, s.dev_begin, s.dev_end});
    }
    if (!have) return host_all;
    if (db != he) throw std::logic_error(std::string("MultiAcceleratorBackend: device rows of ") + nm + " do not start at the host end");
    return RowSplit{hb, he, db, de};
}

void MultiAcceleratorBackend::submit(const MatmulDescriptor* descs, int n) {
    for (int c = 0; c < n_cards(); ++c) {
        scratch_.clear();
        for (int i = 0; i < n; ++i) {
            const MatmulDescriptor& d = descs[i];
            for (const Part& p : parts(d.matrix_id))
                if (p.card == c) {
                    MatmulDescriptor s = d;
                    s.row_begin = p.row_begin;
                    s.row_end = p.row_end;
                    s.m = p.row_end - p.row_begin;
                    scratch_.push_back(s);
                }
        }
        if (!scratch_.empty()) cards_[static_cast<size_t>(c)]->submit(scratch_.data(), static_cast<int>(scratch_.size()));
    }
}

void MultiAcceleratorBackend::kick() {
    for (AcceleratorBackend* c : cards_) c->kick();
}

void MultiAcceleratorBackend::wait() {
    for (AcceleratorBackend* c : cards_) c->wait();
}

bool MultiAcceleratorBackend::supports_moe_offload() const noexcept {
    for (const AcceleratorBackend* c : cards_)
        if (c->supports_moe_offload()) return true;
    return false;
}

int MultiAcceleratorBackend::submit_moe_hot_experts(int layer, int T, const float* x, int64_t ldx, const int32_t* sel, uint8_t* on_dev,
                                                    float* slot_out) {
    const size_t n = static_cast<size_t>(8) * static_cast<size_t>(T);
    std::fill(on_dev, on_dev + n, uint8_t{0});
    int total = 0;
    on_dev_tmp_.resize(n);
    for (AcceleratorBackend* c : cards_) {
        if (!c->supports_moe_offload()) continue;
        std::fill(on_dev_tmp_.begin(), on_dev_tmp_.end(), uint8_t{0});
        const int k = c->submit_moe_hot_experts(layer, T, x, ldx, sel, on_dev_tmp_.data(), slot_out);
        for (size_t i = 0; i < n; ++i) {
            if (on_dev_tmp_[i] && on_dev[i]) throw std::logic_error("MultiAcceleratorBackend: an expert is resident on two cards");
            on_dev[i] = static_cast<uint8_t>(on_dev[i] | on_dev_tmp_[i]);
        }
        total += k;
    }
    return total;
}

void MultiAcceleratorBackend::wait_moe_hot_experts() {
    for (AcceleratorBackend* c : cards_) c->wait_moe_hot_experts();
}

bool MultiAcceleratorBackend::supports_tickets() const noexcept {
    for (const AcceleratorBackend* c : cards_)
        if (!c->supports_tickets()) return false;
    return true;
}

uint64_t MultiAcceleratorBackend::take_ticket() {
    std::vector<uint64_t> per(cards_.size());
    bool any = false;
    for (size_t i = 0; i < cards_.size(); ++i) {
        per[i] = cards_[i]->take_ticket();
        any = any || per[i] != 0;
    }
    if (!any) return 0;
    const uint64_t t = next_ticket_++;
    tickets_[t] = std::move(per);
    return t;
}

void MultiAcceleratorBackend::wait_ticket(uint64_t ticket) {
    if (ticket == 0) return;
    const auto it = tickets_.find(ticket);
    if (it == tickets_.end()) return;  // already covered by a newer wait
    for (size_t i = 0; i < cards_.size(); ++i)
        if (it->second[i]) cards_[i]->wait_ticket(it->second[i]);
    tickets_.erase(tickets_.begin(), std::next(it));  // every older ticket is complete too
}

}  // namespace tritfabric::accel
