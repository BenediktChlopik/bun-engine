// bun-engine — Linux PCIe transport for the FPGA 1768 (tf_shell.sof) through vfio-pci.
//
// Replaces the Win32 KMDF driver: BAR0 is mmap()ed straight from the vfio device fd (a doorbell is one
// MMIO store, no syscall), and the pinned DMA pool is plain anonymous memory mapped into the device's
// IOVA space with VFIO_IOMMU_MAP_DMA (DmaChunk.bus = IOVA). The ring protocol above this layer is unchanged.
//
// STATUS: written against the vfio uapi without hardware at hand; the Gate G4 BAR0 contract check in open()
// is the first thing that validates it on a real board.
#ifndef _WIN32
#include <fcntl.h>
#include <linux/vfio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bun_engine/fpga_transport.hpp"

namespace bun_engine::fpga {

namespace fs = std::filesystem;

namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error("LinuxVfioTransport: " + what + " (" + std::strerror(errno) + ")");
}

uint32_t read_hex(const fs::path& p) {
    std::ifstream f(p);
    std::string s;
    if (!(f >> s)) return 0;
    return static_cast<uint32_t>(std::stoul(s, nullptr, 16));
}

}  // namespace

std::vector<std::string> find_fpga_bdfs() {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/sys/bus/pci/devices", ec)) {
        if (read_hex(e.path() / "vendor") == kPcieVendorId && read_hex(e.path() / "device") == kPcieDeviceId)
            out.push_back(e.path().filename().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

LinuxVfioTransport::LinuxVfioTransport(const LinuxVfioOptions& opt) : opt_(opt) {}
LinuxVfioTransport::~LinuxVfioTransport() { close(); }

void LinuxVfioTransport::open() {
    if (is_open()) return;
    bdf_ = opt_.bdf;
    if (bdf_.empty()) {
        const auto all = find_fpga_bdfs();
        if (all.empty()) throw std::runtime_error("LinuxVfioTransport: no 1172:E003 device in /sys/bus/pci/devices");
        if (opt_.index < 0 || static_cast<size_t>(opt_.index) >= all.size())
            throw std::runtime_error("LinuxVfioTransport: card index " + std::to_string(opt_.index) + " but only " +
                                     std::to_string(all.size()) + " found");
        bdf_ = all[static_cast<size_t>(opt_.index)];
    }

    // IOMMU group of the device (it must be bound to vfio-pci)
    std::error_code ec;
    const fs::path grp_link = fs::read_symlink("/sys/bus/pci/devices/" + bdf_ + "/iommu_group", ec);
    if (ec) throw std::runtime_error("LinuxVfioTransport: " + bdf_ + " has no iommu_group (VT-d off? intel_iommu=on missing?)");
    const std::string grp = grp_link.filename().string();

    auto cleanup_fail = [&](const std::string& what) {
        const int e = errno;
        close();
        errno = e;
        fail(what);
    };

    container_ = ::open("/dev/vfio/vfio", O_RDWR | O_CLOEXEC);
    if (container_ < 0) fail("open /dev/vfio/vfio (modprobe vfio-pci?)");
    if (ioctl(container_, VFIO_GET_API_VERSION) != VFIO_API_VERSION) cleanup_fail("VFIO API version");
    if (!ioctl(container_, VFIO_CHECK_EXTENSION, VFIO_TYPE1v2_IOMMU)) cleanup_fail("VFIO Type1v2 IOMMU unsupported");

    group_ = ::open(("/dev/vfio/" + grp).c_str(), O_RDWR | O_CLOEXEC);
    if (group_ < 0) cleanup_fail("open /dev/vfio/" + grp + " (device not bound to vfio-pci, or no permission)");
    vfio_group_status gs{};
    gs.argsz = sizeof(gs);
    if (ioctl(group_, VFIO_GROUP_GET_STATUS, &gs) != 0) cleanup_fail("VFIO_GROUP_GET_STATUS");
    if (!(gs.flags & VFIO_GROUP_FLAGS_VIABLE)) {
        errno = EBUSY;
        cleanup_fail("IOMMU group " + grp + " not viable (all its devices must be bound to vfio-pci)");
    }
    if (ioctl(group_, VFIO_GROUP_SET_CONTAINER, &container_) != 0) cleanup_fail("VFIO_GROUP_SET_CONTAINER");
    if (ioctl(container_, VFIO_SET_IOMMU, VFIO_TYPE1v2_IOMMU) != 0) cleanup_fail("VFIO_SET_IOMMU");

    device_ = ioctl(group_, VFIO_GROUP_GET_DEVICE_FD, bdf_.c_str());
    if (device_ < 0) cleanup_fail("VFIO_GROUP_GET_DEVICE_FD " + bdf_);

    // BAR0
    vfio_region_info ri{};
    ri.argsz = sizeof(ri);
    ri.index = VFIO_PCI_BAR0_REGION_INDEX;
    if (ioctl(device_, VFIO_DEVICE_GET_REGION_INFO, &ri) != 0) cleanup_fail("VFIO_DEVICE_GET_REGION_INFO(BAR0)");
    if (!(ri.flags & VFIO_REGION_INFO_FLAG_MMAP) || ri.size < reg::kBar0Bytes) {
        errno = EINVAL;
        cleanup_fail("BAR0 not mmap-able or smaller than 64 KiB");
    }
    void* m = mmap(nullptr, ri.size, PROT_READ | PROT_WRITE, MAP_SHARED, device_, static_cast<off_t>(ri.offset));
    if (m == MAP_FAILED) cleanup_fail("mmap BAR0");
    bar0_ = static_cast<volatile uint32_t*>(m);
    bar0_len_ = ri.size;

    // memory space + bus master (vfio-pci leaves bus mastering to the user)
    vfio_region_info ci{};
    ci.argsz = sizeof(ci);
    ci.index = VFIO_PCI_CONFIG_REGION_INDEX;
    if (ioctl(device_, VFIO_DEVICE_GET_REGION_INFO, &ci) != 0) cleanup_fail("VFIO_DEVICE_GET_REGION_INFO(config)");
    uint16_t cmd = 0;
    if (pread(device_, &cmd, 2, static_cast<off_t>(ci.offset + 4)) != 2) cleanup_fail("read PCI command register");
    cmd |= 0x6;  // MEM | BUS_MASTER
    if (pwrite(device_, &cmd, 2, static_cast<off_t>(ci.offset + 4)) != 2) cleanup_fail("write PCI command register");

    if (opt_.validate_contract) {
        const Bar0Check c = check_bar0_contract(*this);
        if (!c.ok) {
            close();
            throw std::runtime_error("LinuxVfioTransport: BAR0 contract: " + c.error);
        }
    }
}

void LinuxVfioTransport::close() noexcept {
    dma_free();
    if (bar0_) munmap(const_cast<uint32_t*>(bar0_), bar0_len_);
    bar0_ = nullptr;
    bar0_len_ = 0;
    if (device_ >= 0) ::close(device_);
    if (group_ >= 0) ::close(group_);
    if (container_ >= 0) ::close(container_);  // also drops all IOMMU mappings
    device_ = group_ = container_ = -1;
}

uint32_t LinuxVfioTransport::read32(uint32_t offset) {
    if (!bar0_ || offset + 4 > bar0_len_ || (offset & 3)) throw std::out_of_range("LinuxVfioTransport::read32: bad offset");
    return bar0_[offset / 4];
}

void LinuxVfioTransport::write32(uint32_t offset, uint32_t value) {
    if (!bar0_ || offset + 4 > bar0_len_ || (offset & 3)) throw std::out_of_range("LinuxVfioTransport::write32: bad offset");
    // The ring/descriptor stores are ordinary cached stores to host RAM; the doorbell must not pass them.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    bar0_[offset / 4] = value;
}

std::span<const DmaChunk> LinuxVfioTransport::dma_alloc(uint32_t n_chunks) {
    if (!is_open()) throw std::logic_error("LinuxVfioTransport::dma_alloc: not open");
    if (n_chunks < 1 || n_chunks > 64) throw std::invalid_argument("LinuxVfioTransport::dma_alloc: 1..64 chunks");
    dma_free();
    const size_t total = static_cast<size_t>(n_chunks) * kChunkBytes;
    // one VA block, 4 MiB aligned by over-allocating; pages are zero-filled and pinned by MAP_DMA
    const size_t span = total + kChunkBytes;
    void* raw = mmap(nullptr, span, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) fail("mmap DMA pool");
    uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + kChunkBytes - 1) & ~(kChunkBytes - 1));
    madvise(base, total, MADV_HUGEPAGE);
    vfio_iommu_type1_dma_map mp{};
    mp.argsz = sizeof(mp);
    mp.flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE;
    mp.vaddr = reinterpret_cast<uintptr_t>(base);
    mp.iova = next_iova_;
    mp.size = total;
    if (ioctl(container_, VFIO_IOMMU_MAP_DMA, &mp) != 0) {
        const int e = errno;
        munmap(raw, span);
        errno = e;
        fail("VFIO_IOMMU_MAP_DMA " + std::to_string(total >> 20) + " MiB (RLIMIT_MEMLOCK too low?)");
    }
    chunks_.resize(n_chunks);
    for (uint32_t i = 0; i < n_chunks; ++i) {
        chunks_[i].va = base + static_cast<size_t>(i) * kChunkBytes;
        chunks_[i].bus = mp.iova + static_cast<uint64_t>(i) * kChunkBytes;
    }
    dma_raw_ = raw;
    dma_raw_len_ = span;
    dma_iova_ = mp.iova;
    dma_len_ = total;
    next_iova_ += total + kChunkBytes;
    return chunks_;
}

uint64_t LinuxVfioTransport::map_peer(const LinuxVfioTransport& peer) {
    if (!is_open() || !peer.is_open()) throw std::logic_error("LinuxVfioTransport::map_peer: both boards must be open");
    if (&peer == this) throw std::invalid_argument("LinuxVfioTransport::map_peer: a board is not its own peer");
    vfio_iommu_type1_dma_map mp{};
    mp.argsz = sizeof(mp);
    mp.flags = VFIO_DMA_MAP_FLAG_READ | VFIO_DMA_MAP_FLAG_WRITE;
    mp.vaddr = reinterpret_cast<uintptr_t>(const_cast<uint32_t*>(peer.bar0_));
    mp.iova = next_iova_;
    mp.size = peer.bar0_len_;
    if (ioctl(container_, VFIO_IOMMU_MAP_DMA, &mp) != 0) fail("VFIO_IOMMU_MAP_DMA of the other board's BAR0");
    next_iova_ += kChunkBytes;
    return mp.iova;
}

void LinuxVfioTransport::dma_free() noexcept {
    if (chunks_.empty()) return;
    if (container_ >= 0) {
        vfio_iommu_type1_dma_unmap un{};
        un.argsz = sizeof(un);
        un.iova = dma_iova_;
        un.size = dma_len_;
        ioctl(container_, VFIO_IOMMU_UNMAP_DMA, &un);
    }
    if (dma_raw_) munmap(dma_raw_, dma_raw_len_);
    dma_raw_ = nullptr;
    chunks_.clear();
}

}  // namespace bun_engine::fpga
#endif  // !_WIN32
