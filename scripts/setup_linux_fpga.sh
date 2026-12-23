#!/usr/bin/env bash
# One-time (per boot) host setup for the FPGA 1768 under Linux. Run as root. Never programs or flashes the board.
#   - checks VT-d / IOMMU, binds every 1172:E003 card to vfio-pci, reserves hugepages, raises memlock limit
# Kernel command line needs:  intel_iommu=on iommu=pt   (reboot once). BIOS: VT-d on, PCIe Gen3, MMIO above 4 GB.
set -euo pipefail
[[ $EUID == 0 ]] || { echo "run as root"; exit 2; }
HUGE="${HUGEPAGES:-0}"   # 2 MiB pages to reserve (e.g. 256 = 512 MiB workspace); 0 = leave alone

[[ -d /sys/kernel/iommu_groups && -n "$(ls -A /sys/kernel/iommu_groups 2>/dev/null)" ]] ||
  { echo "IOMMU inactive: enable VT-d in the BIOS and boot with intel_iommu=on"; exit 1; }
modprobe vfio-pci
found=0
for d in /sys/bus/pci/devices/*; do
  [[ "$(cat "$d/vendor")" == 0x1172 && "$(cat "$d/device")" == 0xe003 ]] || continue
  bdf="$(basename "$d")"; found=$((found+1))
  cur="$(basename "$(readlink -f "$d/driver" 2>/dev/null)" 2>/dev/null || true)"
  if [[ "$cur" != vfio-pci ]]; then
    [[ -n "$cur" ]] && echo "$bdf" > "/sys/bus/pci/drivers/$cur/unbind"
    echo vfio-pci > "$d/driver_override"
    echo "$bdf" > /sys/bus/pci/drivers_probe
  fi
  link="$(cat "$d/current_link_speed" 2>/dev/null || echo ?) x$(cat "$d/current_link_width" 2>/dev/null || echo ?)"
  echo "$bdf -> vfio-pci, link $link, numa node $(cat "$d/numa_node"), iommu group $(basename "$(readlink -f "$d/iommu_group")")"
done
(( found )) || { echo "no 1172:E003 device found (lspci -nn | grep -i 1172; is tf_shell.sof loaded and the machine warm-rebooted?)"; exit 1; }
(( HUGE > 0 )) && sysctl -q vm.nr_hugepages="$HUGE" && echo "hugepages: $HUGE x 2 MiB"
echo "done. As a non-root user also: add the user to the group that owns /dev/vfio/*, and set LimitMEMLOCK=infinity / ulimit -l unlimited."
