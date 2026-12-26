// bun-engine — WP-3.1a user-space FPGA 1768 transport: BAR0 MMIO + pinned DMA pool + descriptor ring.
//
// Layers
// ------
//   FpgaTransport        the device link: BAR0 read32 / write32 and the driver's pinned 4 MiB DMA
//                        chunks (Lab KMDF driver 1.1: IOCTL_PCIE_BAR_{GET_INFO, READ32, WRITE32,
//                        DMA_INFO, DMA_ALLOC, DMA_FREE}; zero kernel driver changes).
//     Win32PcieTransport   the real board (GUID_DEVINTERFACE_PCIE_BAR, 1172:E003, tf_shell.sof).
//     MockFpgaTransport    offline behavioral model of tf_shell (BAR0 registers, sparse DDR4 Ch0/Ch1,
//                          ring fetch, every opcode of ABI 1.0 executed with the WP-2.1 unpackers and
//                          reference math, 16-byte TfFpgaStatus written seq_id last).
//   FpgaRing             transport-independent host side of the frozen ring protocol
//                        (fpga/spec/ddr4_map_and_abi.md section 3): chunk table, ring registers,
//                        descriptors in pinned RAM, ONE doorbell WRITE32 per batch, completion by
//                        spinning (_mm_pause) on the pinned TfFpgaStatus.seq_id — zero MMIO reads on
//                        the hot path.
//
// Pinned pool layout (FpgaRing, n_chunks x 4 MiB, default 16 = 64 MiB):
//   chunk 0  [0, 64 KiB)        descriptor ring (2^ring_log2 x 64 B, <= 1024 entries)
//            [64 KiB, 80 KiB)   status slots (one 16 B TfFpgaStatus per ring entry)
//            [80 KiB, 84 KiB)   head write-back word
//            [128 KiB, 4 MiB)   I/O arena (activations / outputs)
//   chunks 1 .. n-1             I/O arena (decode / spec / prefill activations and outputs) and, at
//                               startup only, the weight-upload staging buffer (60 MiB at n = 16).
// Every arena allocation stays inside one physically contiguous chunk, so one descriptor's
// activation or output range is always one contiguous bus range.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "bun_engine/fpga_protocol.hpp"

namespace bun_engine {
class ThreadPool;
}

namespace bun_engine::fpga {

// One pinned, physically contiguous 4 MiB DMA chunk (driver PCIE_DMA_CHUNK).
struct DmaChunk {
    uint8_t* va = nullptr;  // user virtual address (cached, coherent)
    uint64_t bus = 0;       // device bus address for descriptors
};

// Mock-only side band: the oracle ubatch semantics of a GEMM descriptor so the behavioral model
// can reproduce the M3 arithmetic bit for bit (the real core implements the DSP model and ignores it).
struct RefHint {
    int32_t n_total = 0;     // 0 = batch_B
    int32_t t_off = 0;
    int64_t n_out_full = 0;  // 0 = 4 * rows_per_ch (host + device halves)
};

class FpgaTransport {
public:
    virtual ~FpgaTransport() = default;
    virtual const char* name() const noexcept = 0;
    virtual bool is_mock() const noexcept { return false; }
    // Opens the device (throws std::runtime_error with the reason).
    virtual void open() = 0;
    virtual void close() noexcept = 0;
    virtual bool is_open() const noexcept = 0;
    virtual uint32_t read32(uint32_t offset) = 0;
    virtual void write32(uint32_t offset, uint32_t value) = 0;
    // Allocates the pinned pool (n_chunks x 4 MiB, n_chunks <= 64); returns the chunks.
    virtual std::span<const DmaChunk> dma_alloc(uint32_t n_chunks) = 0;
    virtual void dma_free() noexcept = 0;
    virtual std::span<const DmaChunk> dma_chunks() const noexcept = 0;
    // Mock-only reference numerics of descriptor seq_id (no-op on hardware).
    virtual void set_ref_hint(uint32_t seq_id, const RefHint& hint) {
        (void)seq_id;
        (void)hint;
    }

    double read_temp_c();         // BAR0 TEMP decoded (Lab 03 Arria 10 sensor formula)
    uint32_t read_ddr_status();   // BAR0 DDR_STATUS
};

// Arria 10 temperature sensor: [9:0] latched code, T = code * 693 / 1024 - 265 (Lab cap_temp.c).
double decode_temp_c(uint32_t temp_reg);

// BAR0 contract of tf_shell ABI 1.0 (ID, SHELL_ID, CAPS DDR4 | DMA, VERSION, DDR_STATUS Ch0 / Ch1
// calibrated, geometry registers).
struct Bar0Check {
    bool ok = false;
    std::string error;  // first violation ("" when ok)
    uint32_t id = 0, shell_id = 0, caps = 0, caps2 = 0, version = 0, ddr_status = 0, temp_raw = 0;
    uint32_t clk_hz = 0, chunk_shift = 0, chunk_count = 0, ddr_words_ch = 0, ddr_word_bytes = 0, ddr_info = 0;
    uint32_t status = 0;
    double temp_c = 0.0;
};
Bar0Check check_bar0_contract(FpgaTransport& t);

// ---- real board ----------------------------------------------------------------------------------
struct Win32Options {
    bool validate_contract = true;  // open() throws unless check_bar0_contract() passes
};
class Win32PcieTransport final : public FpgaTransport {
public:
    explicit Win32PcieTransport(const Win32Options& opt = {});
    ~Win32PcieTransport() override;
    Win32PcieTransport(const Win32PcieTransport&) = delete;
    Win32PcieTransport& operator=(const Win32PcieTransport&) = delete;
    const char* name() const noexcept override { return "win32-pcie-1768"; }
    void open() override;
    void close() noexcept override;
    bool is_open() const noexcept override;
    uint32_t read32(uint32_t offset) override;
    void write32(uint32_t offset, uint32_t value) override;
    std::span<const DmaChunk> dma_alloc(uint32_t n_chunks) override;
    void dma_free() noexcept override;
    std::span<const DmaChunk> dma_chunks() const noexcept override { return chunks_; }
    const std::string& device_path() const noexcept { return path_; }
    uint64_t bar_phys() const noexcept { return bar_phys_; }

private:
    Win32Options opt_;
    void* handle_ = nullptr;  // HANDLE (INVALID_HANDLE_VALUE when closed)
    std::string path_;
    uint64_t bar_phys_ = 0;
    std::vector<DmaChunk> chunks_;
};

// ---- real board, Linux (VFIO) ------------------------------------------------------------------------
// BAR0 is mapped into user space through vfio-pci; the DMA pool is ordinary anonymous memory mapped into the
// device's IOVA space with VFIO_IOMMU_MAP_DMA (DmaChunk.bus is the IOVA). Setup (as root):
//   modprobe vfio-pci; echo 1172 e003 > /sys/bus/pci/drivers/vfio-pci/new_id   (kernel cmdline: intel_iommu=on)
// Needs an IOMMU (VT-d) and RLIMIT_MEMLOCK >= pool size (256 MiB at 64 chunks) unless run as root.
struct LinuxVfioOptions {
    bool validate_contract = true;  // open() throws unless check_bar0_contract() passes
    std::string bdf;                // "0000:03:00.0"; empty = the `index`-th 1172:E003 device found in sysfs
    int index = 0;                  // which card when several are present (multi-card work)
};
#ifndef _WIN32
// 1172:E003 devices in sysfs order ("0000:03:00.0", ...); empty when none.
std::vector<std::string> find_fpga_bdfs();
class LinuxVfioTransport final : public FpgaTransport {
public:
    explicit LinuxVfioTransport(const LinuxVfioOptions& opt = {});
    ~LinuxVfioTransport() override;
    LinuxVfioTransport(const LinuxVfioTransport&) = delete;
    LinuxVfioTransport& operator=(const LinuxVfioTransport&) = delete;
    const char* name() const noexcept override { return "linux-vfio-1768"; }
    void open() override;
    void close() noexcept override;
    bool is_open() const noexcept override { return bar0_ != nullptr; }
    uint32_t read32(uint32_t offset) override;
    void write32(uint32_t offset, uint32_t value) override;
    std::span<const DmaChunk> dma_alloc(uint32_t n_chunks) override;
    void dma_free() noexcept override;
    std::span<const DmaChunk> dma_chunks() const noexcept override { return chunks_; }
    const std::string& bdf() const noexcept { return bdf_; }
    // Makes the other board's BAR0 (registers and 32 KiB scratch RAM at 0x8000) writable for THIS board's DMA, without the CPU in between.
    // Returns its bus address. Valid until close(). Whether the PCIe root complex forwards such writes depends on the mainboard.
    uint64_t map_peer(const LinuxVfioTransport& peer);

private:
    LinuxVfioOptions opt_;
    int container_ = -1, group_ = -1, device_ = -1;
    volatile uint32_t* bar0_ = nullptr;
    size_t bar0_len_ = 0;
    std::string bdf_;
    std::vector<DmaChunk> chunks_;
    uint64_t next_iova_ = 0x1'0000'0000ull;  // above the 32-bit hole, never reused within one open
    void* dma_raw_ = nullptr;
    size_t dma_raw_len_ = 0;
    uint64_t dma_iova_ = 0, dma_len_ = 0;
};
#endif

// ---- offline behavioral model ----------------------------------------------------------------------
enum class MockNumerics : uint8_t {
    kM3 = 0,   // M3 reference kernels (bit-identical to the host engine; uses RefHint)
    kDsp = 1,  // exact DSP model (integer sub-block sums, double accumulation): the RTL target
};
struct MockOptions {
    uint64_t ddr_words_per_ch = kDdrWordsPerCh;  // model capacity (<= 2^25; pages committed on write)
    int compute_threads = 4;                     // worker pool for the GEMM rows (unpinned)
    MockNumerics numerics = MockNumerics::kM3;
    double temp_c = 47.1;           // test hook: the die temperature it reports
    int64_t hot_after = -1;         // test hook: from that many descriptors on it reports 110 C (< 0: never)
    int64_t fail_after = -1;        // test hook: every descriptor from that one on fails (< 0: never)
    uint32_t clk_hz = 300'000'000;               // reported matrix-core clock (cycle model)
    int worker_spin_us = 500;                    // doorbell poll budget before the worker sleeps
    bool fail_calibration = false;               // test hook: DDR_STATUS reports Ch1 cal fail
    int64_t flip_ch1_word = -1;                  // test hook: uploads store this Ch1 word with one wrong bit
    uint64_t unpack_cache_bytes = 3ull << 30;    // decoded trunk / lm_head rows kept across descriptors
};
struct MockStats {
    uint64_t doorbells = 0, descriptors = 0, h2d_words = 0, d2h_words = 0, gemm_words = 0, errors = 0;
    uint64_t cache_hits = 0, cache_misses = 0;
};

class MockFpgaTransport final : public FpgaTransport {
public:
    explicit MockFpgaTransport(const MockOptions& opt = {});
    ~MockFpgaTransport() override;
    MockFpgaTransport(const MockFpgaTransport&) = delete;
    MockFpgaTransport& operator=(const MockFpgaTransport&) = delete;
    const char* name() const noexcept override { return "mock-tf-shell"; }
    bool is_mock() const noexcept override { return true; }
    void open() override;
    void close() noexcept override;
    bool is_open() const noexcept override;
    uint32_t read32(uint32_t offset) override;
    void write32(uint32_t offset, uint32_t value) override;
    std::span<const DmaChunk> dma_alloc(uint32_t n_chunks) override;
    void dma_free() noexcept override;
    std::span<const DmaChunk> dma_chunks() const noexcept override;
    void set_ref_hint(uint32_t seq_id, const RefHint& hint) override;
    void set_temp_c(double c);  // test hook: the die temperature from now on

    // Back door for tests (no PCIe involved): direct DDR word access.
    void ddr_write(int ch, uint32_t word_addr, const uint8_t* src, uint64_t n_words);
    void ddr_read(int ch, uint32_t word_addr, uint8_t* dst, uint64_t n_words) const;
    uint64_t ddr_committed_bytes() const;
    MockStats stats() const;

    struct Impl;

private:
    std::unique_ptr<Impl> p_;
};

// ---- host side of the ring protocol --------------------------------------------------------------
struct RingConfig {
    uint32_t n_chunks = 16;         // pinned pool: 16 x 4 MiB = 64 MiB
    uint32_t ring_log2 = 10;        // 1024 descriptors (64 KiB)
    double timeout_s = 10.0;        // completion poll timeout
    // Emergency stop (FpgaRing::guard): above this die temperature no work starts and no result is handed out. < 0: the environment's
    // BUN_ENGINE_TEMP_LIMIT, default 90; 0: off.
    double temp_limit_c = -1.0;
    double temp_every_s = 0.01;     // read the temperature at most this often (one MMIO read)
    bool status_per_desc = true;    // every descriptor writes its own record (cycles / errors per op);
                                    // false = FL_NO_STATUS on all but the last of a batch
    bool head_writeback = false;
};

// A batch of descriptors published by one doorbell.
struct RingTicket {
    uint32_t first = 0;     // ring index of the first descriptor
    uint32_t count = 0;
    uint32_t last_seq = 0;  // seq_id of the last descriptor (the one the host polls)
    int64_t t_doorbell = 0; // QPC ticks at the doorbell write
};

struct RingResult {
    uint32_t err_flags = 0;      // OR of every record's err_flags
    uint64_t cycles = 0;         // sum of the records' core cycles
    uint64_t last_cycles = 0;    // the last descriptor's cycles
    uint32_t first_err_seq = 0;  // seq_id of the first failing record (err_flags != 0)
    double wait_us = 0;          // host time blocked in the poll
    double roundtrip_us = 0;     // doorbell write -> completion observed
};

class FpgaRing {
public:
    FpgaRing() = default;
    ~FpgaRing();
    FpgaRing(const FpgaRing&) = delete;
    FpgaRing& operator=(const FpgaRing&) = delete;

    // Allocates the pool, programs CHUNK_TABLE, RING_*, resets and enables the ring.
    void open(FpgaTransport& t, const RingConfig& cfg = {});
    void close() noexcept;
    bool is_open() const noexcept { return t_ != nullptr; }
    FpgaTransport& transport() { return *t_; }
    const RingConfig& config() const { return cfg_; }
    uint32_t ring_entries() const { return entries_; }

    // ---- I/O arena (ring allocator, never crosses a 4 MiB chunk) ----
    // Allocations advance a cursor through the chunks and wrap around; the fence (WP-3.3: the first byte of the
    // oldest batch still live) bounds the cursor to one lap past it, so outstanding batches keep their buffers.
    // arena_reset() (nothing live) restarts at the arena's first byte with the fence there — exactly the WP-3.1
    // bump allocator when batches complete one at a time.
    struct Buf {
        uint8_t* va = nullptr;
        uint64_t bus = 0;
        size_t bytes = 0;
        explicit operator bool() const { return va != nullptr; }
    };
    // Returns an empty Buf when the arena cannot hold `bytes` (caller flushes and resets).
    Buf arena_alloc(size_t bytes, size_t align = 64);
    void arena_reset();
    uint64_t arena_mark() const { return arena_pos_; }  // cursor (virtual position: lap * span + offset)
    void arena_fence(uint64_t pos) {                     // first byte of the oldest live batch (<= cursor)
        arena_fence_ = pos;
        arena_fenced_ = true;
    }
    size_t arena_max_alloc() const;  // largest single allocation (one chunk)
    size_t arena_capacity() const;
    // Whole chunks [first, first + n) as a staging area (startup weight upload; arena unused).
    Buf chunk(uint32_t index) const;
    uint32_t n_chunks() const { return static_cast<uint32_t>(chunks_.size()); }

    // ---- descriptors ----
    // Free ring entries for the next batch.
    uint32_t free_entries() const;
    // Copies d into the ring (assigns seq_id and the status address); returns the seq_id.
    // status_bus != 0: the completion record goes there instead of to this host's memory (e.g. into another board, see
    // LinuxVfioTransport::map_peer); such a descriptor must not be the last one of a batch.
    uint32_t enqueue(const TfFpgaDesc& d, const RefHint* hint = nullptr, uint64_t status_bus = 0);
    uint32_t pending() const { return tail_ - batch_first_; }  // enqueued, not yet published
    // Publishes everything enqueued since the last doorbell with ONE WRITE32.
    RingTicket doorbell();
    // Spins (_mm_pause) on the pinned seq_id of the ticket's last descriptor; zero MMIO reads.
    // Throws std::runtime_error on timeout.
    RingResult wait(const RingTicket& tk);
    // Convenience: enqueue one, doorbell, wait.
    RingResult run1(const TfFpgaDesc& d, const RefHint* hint = nullptr);
    // Core cycles in the completion record of free-running ring index `index` (valid once the
    // ticket holding it completed; per-descriptor records need RingConfig::status_per_desc).
    uint64_t record_cycles(uint32_t index) const;
    // Diagnostics (MMIO reads; never on the hot path).
    uint32_t read_err_flags();
    void clear_errors();
    // Why the ring stopped for good (overheating, a board that did not answer), "" while it works. Cleared by open().
    const std::string& fault() const { return fault_; }
    uint64_t total_doorbells() const { return doorbells_; }

private:
    TfFpgaStatus* status_slot(uint32_t idx) const;
    void guard();  // throws if the ring stopped for good, or if the die is above the limit
    double temp_limit_ = 0;
    int64_t temp_checked_ = 0;
    std::string fault_;
    FpgaTransport* t_ = nullptr;
    RingConfig cfg_;
    std::vector<DmaChunk> chunks_;
    uint32_t entries_ = 0;
    TfFpgaDesc* ring_ = nullptr;
    uint64_t ring_bus_ = 0;
    uint8_t* status_va_ = nullptr;
    uint64_t status_bus_ = 0;
    uint32_t tail_ = 0;          // free-running producer index
    uint32_t batch_first_ = 0;   // first descriptor of the batch being built
    uint32_t completed_ = 0;     // free-running index up to which every descriptor completed
    uint32_t seq_ = 0;           // next seq_id
    uint64_t doorbells_ = 0;
    // arena ring: virtual positions lap * span + chunk * 4 MiB + offset (chunk 0 starts at the 128 KiB arena base)
    uint64_t arena_pos_ = 0;
    uint64_t arena_fence_ = 0;
    bool arena_fenced_ = false;
};

// QPC helpers shared by the backend and the tools.
int64_t qpc_now();
double qpc_us(int64_t ticks);

}  // namespace bun_engine::fpga
