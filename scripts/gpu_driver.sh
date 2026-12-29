#!/usr/bin/env bash
# gpu_driver.sh - NVIDIA driver check / installation for the GPU that runs Bantam (RTX 2060, GTX 1660 family, other Turing+ cards).
#   scripts/gpu_driver.sh           check only: card, driver, CUDA toolkit; changes nothing (exit code 0 = ready)
#   scripts/gpu_driver.sh install   Ubuntu: install the driver Ubuntu recommends for this card (asks first, needs sudo, then a reboot)
# The driver itself is NVIDIA's. RTX 20 and GTX 16 cards are "Turing" (CUDA architecture sm_75).
set -euo pipefail
SYS="${SYSFS:-/sys}"
MIN=525.60.13      # oldest driver that runs programs built with a CUDA 12.x toolkit
ok=1
say() { printf '%-9s %s\n' "$1" "$2"; }
older() { [[ "$1" != "$2" && "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" == "$1" ]]; }

card_name() {  # PCI ids of the cards this project is about; anything else is named by nvidia-smi / lspci
  case "$1" in
    0x1f08 | 0x1e89) echo "GeForce RTX 2060 (6 GB)" ;;
    0x1f03) echo "GeForce RTX 2060 12 GB" ;;
    0x1f06 | 0x1f42 | 0x1f47) echo "GeForce RTX 2060 SUPER (8 GB)" ;;
    0x1f11 | 0x1f12 | 0x1f15 | 0x1f51 | 0x1f55) echo "GeForce RTX 2060 (laptop)" ;;
    0x2184) echo "GeForce GTX 1660 (6 GB)" ;;
    0x2182) echo "GeForce GTX 1660 Ti (6 GB)" ;;
    0x21c4) echo "GeForce GTX 1660 SUPER (6 GB)" ;;
    *) echo "NVIDIA device ${1#0x}" ;;
  esac
}

check() {
  local d n=0 drv
  for d in "$SYS"/bus/pci/devices/*; do
    [[ "$(cat "$d/vendor" 2>/dev/null)" == 0x10de && "$(cat "$d/class" 2>/dev/null)" == 0x03* ]] || continue
    n=$((n + 1))
    drv="$(basename "$(readlink -f "$d/driver" 2>/dev/null)" 2>/dev/null || true)"
    say "card" "$(card_name "$(cat "$d/device")"), PCI $(basename "$d"), kernel driver: ${drv:-none}"
    case "$drv" in
      nvidia) ;;
      nouveau) say "problem" "the open-source nouveau driver is active; Bantam needs NVIDIA's driver"; ok=0 ;;
      vfio-pci) say "problem" "the card is reserved for virtual machines (vfio-pci)"; ok=0 ;;
      *) say "problem" "no driver is loaded"; ok=0 ;;
    esac
  done
  ((n)) || { say "problem" "no NVIDIA graphics card found on the PCI bus (is it seated and powered?)"; ok=0; }

  local q
  if q="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null)" && [[ -n "$q" ]]; then
    say "driver" "$q"
    drv="$(head -1 <<<"$q" | awk -F', *' '{print $2}')"
    if older "$drv" "$MIN"; then say "problem" "driver $drv is older than $MIN, the minimum for CUDA 12.x"; ok=0; fi
  else
    say "problem" "nvidia-smi does not work: the driver is missing, or it was updated and the machine needs a reboot"; ok=0
  fi

  if command -v nvcc >/dev/null; then
    local v; v="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p')"
    say "toolkit" "CUDA $v"
    if [[ "${v%%.*}" != 12 ]]; then say "problem" "Bantam's build is tested with CUDA 12.x; 13.x cannot build one of its targets (sm_61)"; ok=0; fi
  else
    say "toolkit" "no nvcc: needed for bin/bun-engine llama build (CUDA toolkit 12.x), not for Bantam's Docker image"
  fi
  ((ok)) && say "result" "ready" || say "result" "not ready; on Ubuntu: scripts/gpu_driver.sh install"
  ((ok))
}

install() {
  . "${OS_RELEASE:-/etc/os-release}"
  if [[ "${ID:-}" != ubuntu && " ${ID_LIKE:-} " != *" ubuntu "* ]] || ! command -v ubuntu-drivers >/dev/null; then
    echo "Automatic installation covers Ubuntu with the ubuntu-drivers-common package."
    echo "Other systems: https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/ (any driver >= $MIN that lists your card)."
    exit 2
  fi
  echo "Ubuntu knows these drivers for your hardware:"; ubuntu-drivers devices || true
  if command -v mokutil >/dev/null && mokutil --sb-state 2>/dev/null | grep -q enabled; then
    echo "Note: Secure Boot is on. The installer may ask for a password and show a blue 'MOK' screen at the next boot: choose 'Enroll MOK' there."
  fi
  local a; read -r -p "Install the recommended one now with 'sudo ubuntu-drivers install'? [y/N] " a
  [[ "$a" == [yYjJ]* ]] || { echo "nothing changed"; exit 1; }
  sudo ubuntu-drivers install
  echo "Done. Reboot, then run scripts/gpu_driver.sh again."
}

case "${1:-check}" in
  check) check ;;
  install) install ;;
  *) sed -n '2,/^set -/{/^#/s/^# \{0,1\}//p}' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
