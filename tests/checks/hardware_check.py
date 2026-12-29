#!/usr/bin/env python3
"""scripts/tools/hardware.py against made-up /sys and /proc trees, udevadm and nvidia-smi: what it finds and what it calls a limit.

usage: python3 tests/checks/hardware_check.py [-v]
"""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VERBOSE, failed = "-v" in sys.argv, []


def check(what, ok, more=""):
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", what, "" if ok else "  " + str(more)))
    if not ok:
        failed.append(what)


def write(base, path, text):
    p = os.path.join(base, path.lstrip("/"))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text + "\n")


def link(base, path, speed, width, top_speed, top_width):
    for name, v in (("current_link_speed", "%s GT/s PCIe" % speed), ("current_link_width", width), ("max_link_speed", "%s GT/s PCIe" % top_speed), ("max_link_width", top_width)):
        write(base, path + "/" + name, str(v))


def device(base, address, cls, vendor, dev, port, card):
    """a device behind a port; bus/pci/devices/<address> links to it, as in sysfs"""
    at = "devices/pci0000:00/0000:00:0%s.0/%s" % (address[-6], address)
    write(base, at + "/class", cls)
    write(base, at + "/vendor", vendor)
    write(base, at + "/device", dev)
    link(base, at, *card)
    link(base, os.path.dirname(at), *port)
    os.makedirs(os.path.join(base, "bus/pci/devices"), exist_ok=True)
    os.symlink(os.path.join(base, at), os.path.join(base, "bus/pci/devices", address))


def tool(bin_dir, name, out):
    p = os.path.join(bin_dir, name)
    with open(p, "w") as f:
        f.write("#!/bin/sh\ncat <<'END'\n%s\nEND\n" % out)
    os.chmod(p, 0o755)


def machine(good):
    t = tempfile.mkdtemp()
    sys_dir, proc, bin_dir = t + "/sys", t + "/proc", t + "/bin"
    os.makedirs(bin_dir)
    write(sys_dir, "class/dmi/id/board_vendor", "ASUS")
    write(sys_dir, "class/dmi/id/board_name", "TUF B550-PLUS")
    write(sys_dir, "class/dmi/id/bios_version", "3607")
    write(sys_dir, "class/dmi/id/bios_date", "03/22/2024")
    write(proc, "cpuinfo", "".join("processor\t: %d\nmodel name\t: AMD Ryzen 7 5800X 8-Core Processor\nphysical id\t: 0\ncore id\t\t: %d\nflags\t\t: fpu sse2 avx avx2\n\n" % (i, i % 8) for i in range(16)))
    write(proc, "meminfo", "MemTotal:       16305000 kB\nSwapTotal:       8388604 kB")
    write(sys_dir, "devices/system/cpu/cpu0/cpufreq/scaling_governor", "schedutil" if good else "powersave")
    write(sys_dir, "devices/system/cpu/cpu0/cpufreq/scaling_driver", "acpi-cpufreq")
    for n in range(1 if good else 2):
        write(sys_dir, "devices/system/node/node%d/cpulist" % n, "0-15")
    # GPU: gen4 x16 card (idle: gen1), in a good slot or in a gen3 x4 one
    device(sys_dir, "0000:01:00.0", "0x030000", "0x10de", "0x2504", ("16.0", 16, "16.0", 16) if good else ("2.5", 4, "8.0", 4),
           ("2.5", 16, "16.0", 16) if good else ("2.5", 4, "16.0", 16))
    device(sys_dir, "0000:02:00.0", "0x010802", "0x144d", "0xa80a", ("16.0", 4, "16.0", 4), ("16.0", 4, "16.0", 4))
    if not good:  # an FPGA board that trained at x4 in an x8 slot
        device(sys_dir, "0000:03:00.0", "0x058000", "0x1172", "0xe003", ("8.0", 4, "8.0", 8), ("8.0", 4, "8.0", 8))
    for i, (name, temps) in enumerate((("k10temp", [45000 if good else 91000]), ("nvme", [40000, 38000]))):
        write(sys_dir, "class/hwmon/hwmon%d/name" % i, name)
        for j, v in enumerate(temps):
            write(sys_dir, "class/hwmon/hwmon%d/temp%d_input" % (i, j + 1), str(v))
    mods = [("DIMM_A2", 3200, 3200), ("DIMM_B2", 3200, 3200)] if good else [("DIMM_A2", 3200, 2133)]
    udev = ["DMI_MEMORY_ID=1", "MEMORY_ARRAY_NUM_DEVICES=4", "MEMORY_DEVICE_0_PRESENT=0", "MEMORY_DEVICE_0_LOCATOR=DIMM_A1"]
    for k, (slot, rated, runs) in enumerate(mods, 1):
        udev += ["MEMORY_DEVICE_%d_%s=%s" % (k, a, b) for a, b in (("LOCATOR", slot), ("SIZE", 8 << 30), ("SPEED_MTS", rated), ("CONFIGURED_SPEED_MTS", runs))]
    tool(bin_dir, "udevadm", "\n".join(udev))
    tool(bin_dir, "nvidia-smi", "00000000:01:00.0, NVIDIA GeForce RTX 3060, 12288, %d, 170.00, 0, %d" % ((38, 12) if good else (84, 900)))
    for n in range(3):  # the IOMMU: passes everything through, or translates every copy to a card
        write(sys_dir, "kernel/iommu_groups/%d/type" % n, "identity" if good else "DMA-FQ")
    env = dict(os.environ, BUN_ENGINE_SYS=sys_dir, BUN_ENGINE_PROC=proc, PATH=bin_dir + os.pathsep + os.environ["PATH"], BUN_ENGINE_FREE_GIB="60" if good else "12")
    return t, env


def run(env, *args):
    r = subprocess.run([sys.executable, ROOT + "/scripts/tools/hardware.py", *args], capture_output=True, text=True, env=env, timeout=60)
    if VERBOSE:
        print(r.stdout + r.stderr)
    return r


_, env = machine(good=True)
r = run(env)
check("a good PC: exit 0, no limit", r.returncode == 0 and "no limit found" in r.stdout, r.stdout + r.stderr)
check("it names board, CPU, RAM modules and the GPU's link", all(x in r.stdout for x in (
    "ASUS TUF B550-PLUS (BIOS 3607", "8 cores, 16 threads", "8 GiB at 3200 MT/s, 8 GiB at 3200 MT/s", "NVIDIA GeForce RTX 3060, 12288 MiB, 38 C",
    "now gen1 x16, 4.0 GB/s, at best gen4 x16")), r.stdout)
_, env = machine(good=False)
r = run(env, "--json")
j = json.loads(r.stdout) if r.returncode == 0 else {}
found = "\n".join(j.get("limits", []))
for what, words in (("GPU in an x4 slot", "GPU 0000:01:00.0: its slot gives x4 of x16"), ("GPU slot slower than the card", "slot is gen3, the card gen4"),
                    ("board trained narrower than possible", "FPGA board 0000:03:00.0: the link runs at x4 although x8 is possible"),
                    ("RAM below its rating", "RAM runs at 2133 MT/s, the modules are rated for 3200"), ("one module", "single channel"),
                    ("powersave on acpi-cpufreq", "governor powersave"), ("two memory nodes", "2 memory nodes"), ("hot GPU", "RTX 3060 is at 84 C"),
                    ("hot CPU", "k10temp is at 91 C"), ("an IOMMU that translates", "The IOMMU translates every copy to a card (DMA-FQ)"),
                    ("video memory in use before a model is loaded", "RTX 3060: 900 MiB of its memory are in use")):
    check(what, words in found, found)
check("the NVMe at x4 and 40 C is no limit", "NVMe" not in found and "nvme" not in found, found)
probe = "import sys; sys.path.insert(0, %r); import script_folders; import tries; print(chr(10).join(tries.machine(%%s)))" % (ROOT + "/scripts")
r = subprocess.run([sys.executable, "-c", probe % "0"], capture_output=True, text=True, env=env, timeout=60)
check("the tuners print these limits before their first start, without the one about the disk", "its slot gives x4 of x16" in r.stdout and "900 MiB of its memory" in r.stdout
      and "The IOMMU translates" in r.stdout and "download" not in r.stdout, r.stdout + r.stderr)
r = subprocess.run([sys.executable, "-c", probe % "1"], capture_output=True, text=True, env=env, timeout=60)
check("... what another card holds of its memory is not this card's limit", "its slot gives x4 of x16" in r.stdout and "900 MiB" not in r.stdout, r.stdout + r.stderr)
empty = tempfile.mkdtemp()
quiet = tempfile.mkdtemp()  # a PATH without nvidia-smi and udevadm
r = run(dict(os.environ, BUN_ENGINE_SYS=empty, BUN_ENGINE_PROC=empty, PATH=quiet))
check("nothing readable: unknown, no crash", r.returncode == 0 and "RAM       : unknown" in r.stdout and "GPU       : none found" in r.stdout, r.stdout + r.stderr)
r = subprocess.run([sys.executable, ROOT + "/scripts/tools/hardware.py"], capture_output=True, text=True, timeout=60)  # this machine, unchanged
check("this machine: runs without root", r.returncode == 0 and "mainboard" in r.stdout, r.stderr)
print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
