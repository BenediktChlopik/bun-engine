#!/usr/bin/env python3
"""What limits this PC: mainboard, PCIe width and speed, NUMA, RAM speed, IOMMU, video memory in use, temperatures, free disk. No root, changes nothing.

usage: bin/bun-engine hardware [--json]
Reads /sys and /proc, udev's memory data (udevadm) and nvidia-smi; what none of them says is "unknown".
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYS = os.environ.get("BUN_ENGINE_SYS", "/sys")  # other trees: tests/checks/hardware_check.py
PROC = os.environ.get("BUN_ENGINE_PROC", "/proc")
GIB = 1 << 30
LANE = {2.5: 0.25, 5.0: 0.5, 8.0: 0.985, 16.0: 1.969, 32.0: 3.938}  # GB/s of one lane and direction
GEN = {2.5: 1, 5.0: 2, 8.0: 3, 16.0: 4, 32.0: 5}


def read(path, default=None):
    try:
        with open(path, errors="replace") as f:
            return f.read().strip()
    except OSError:
        return default


def output(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def number(s, default=None):
    m = re.match(r"\s*(-?\d+(\.\d+)?)", s or "")
    return float(m[1]) if m else default


def cpu():
    text = read(PROC + "/cpuinfo", "")
    model = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
    cores = {(p, c) for p, c in re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", text)}
    flags = re.search(r"^flags\s*:\s*(.+)$", text, re.M)
    freq = SYS + "/devices/system/cpu/cpu0/cpufreq/"
    return {"model": model[1] if model else None, "cores": len(cores) or None, "threads": len(re.findall(r"^processor\s*:", text, re.M)) or None,
            "avx2": "avx2" in flags[1].split() if flags else None, "governor": read(freq + "scaling_governor"), "driver": read(freq + "scaling_driver")}


def memory():
    info = dict(re.findall(r"^(\w+):\s+(\d+) kB", read(PROC + "/meminfo", ""), re.M))
    udev = dict(x.split("=", 1) for x in output(["udevadm", "info", "--query=property", "--path=" + SYS + "/devices/virtual/dmi/id"]).splitlines() if "=" in x)
    modules = []
    for i in sorted({int(m[1]) for k in udev for m in [re.match(r"MEMORY_DEVICE_(\d+)_", k)] if m}):
        d = {k.split("_", 3)[3].lower(): v for k, v in udev.items() if k.startswith("MEMORY_DEVICE_%d_" % i)}
        if d.get("present") != "0" and number(d.get("size")):
            modules.append({"slot": d.get("locator"), "gib": round(number(d["size"]) / GIB), "rated": number(d.get("speed_mts")),
                            "runs": number(d.get("configured_speed_mts"))})
    return {"gib": int(info["MemTotal"]) / (1 << 20) if "MemTotal" in info else None, "swap_gib": int(info.get("SwapTotal", 0)) / (1 << 20), "modules": modules}


def link(path):
    """(GT/s, lanes) now and at best for a PCIe device or port; None where it does not say"""
    speed = lambda name: number(read(path + "/" + name))
    return {k: speed(k) for k in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width")}


def pci():
    found = []
    for d in sorted(glob.glob(SYS + "/bus/pci/devices/*")):
        cls, vendor, device = read(d + "/class", ""), read(d + "/vendor", ""), read(d + "/device", "")
        kind = "gpu" if cls.startswith(("0x0300", "0x0302")) else "fpga" if (vendor, device) == ("0x1172", "0xe003") else "nvme" if cls.startswith("0x0108") else None
        if not kind:
            continue
        real = os.path.realpath(d)
        port = os.path.dirname(real)
        found.append({"kind": kind, "address": os.path.basename(d), "link": link(real),
                      "port": link(port) if os.path.exists(port + "/max_link_width") else None})
    return found


def gpus():
    fields = ["pci.bus_id", "name", "memory.total", "temperature.gpu", "power.limit", "index", "memory.used"]
    out = []
    for line in output(["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"]).splitlines():
        v = [x.strip() for x in line.split(",")]
        if len(v) == len(fields):
            out.append({"address": v[0].lower()[-12:], "name": v[1], "mib": number(v[2]), "temp": number(v[3]), "watt": number(v[4]), "index": v[5], "used": number(v[6])})
    return out


def temperatures():
    """the hottest sensor of each hwmon chip, in C"""
    out = {}
    for d in sorted(glob.glob(SYS + "/class/hwmon/hwmon*")):
        name = read(d + "/name", os.path.basename(d))
        values = [number(read(f)) for f in glob.glob(d + "/temp*_input")]
        values = [v / 1000 for v in values if v is not None]
        if values:
            out[name] = max(max(values), out.get(name, 0))
    return out


def collect():
    dmi = SYS + "/class/dmi/id/"
    disk = ROOT + "/models" if os.path.isdir(ROOT + "/models") else ROOT
    return {"board": " ".join(x for x in (read(dmi + "board_vendor"), read(dmi + "board_name")) if x) or None,
            "bios": " ".join(x for x in (read(dmi + "bios_version"), read(dmi + "bios_date")) if x) or None,
            "cpu": cpu(), "memory": memory(), "numa_nodes": len(glob.glob(SYS + "/devices/system/node/node[0-9]*")) or None,
            "pci": pci(), "gpus": gpus(), "temperatures": temperatures(), "free_disk_gib": float(os.environ.get("BUN_ENGINE_FREE_GIB") or shutil.disk_usage(disk).free / GIB),
            "iommu": sorted({x for x in (read(p) for p in glob.glob(SYS + "/kernel/iommu_groups/*/type")) if x})}  # "identity": passed through


def best(dev, what):
    """the most that device and slot manage together"""
    v = [x for x in (dev["link"]["max_link_" + what], (dev["port"] or {}).get("max_link_" + what)) if x]
    return min(v) if v else None


def describe_link(speed, width):
    if not speed or not width:
        return "unknown"
    return "gen%s x%d" % (GEN.get(speed, "?"), width) + (", %.1f GB/s" % (LANE[speed] * width) if speed in LANE else "")


def limits(f, speed=False):
    """one line per thing that costs speed or safety here. speed: only what slows an engine down ("strata tune" and "rusting tune" print it)"""
    out = []
    for d in f["pci"]:
        name = {"gpu": "GPU", "fpga": "FPGA board", "nvme": "NVMe SSD"}[d["kind"]] + " " + d["address"]
        gen, width = best(d, "speed"), best(d, "width")
        now = d["link"]["current_link_width"]
        want = {"gpu": 16, "fpga": 8, "nvme": 4}[d["kind"]]
        if width and width < min(want, d["link"]["max_link_width"] or want):
            out.append("%s: its slot gives x%d of x%d. Data moves %.0fx slower; use a slot with more lanes." % (name, width, want, min(want, d["link"]["max_link_width"] or want) / width))
        if now and width and now < width:
            out.append("%s: the link runs at x%d although x%d is possible. Reseat the card or check the slot's settings in the BIOS." % (name, now, width))
        if gen and d["link"]["max_link_speed"] and gen < d["link"]["max_link_speed"]:
            out.append("%s: the slot is gen%s, the card gen%s." % (name, GEN.get(gen, "?"), GEN.get(d["link"]["max_link_speed"], "?")))
    m = f["memory"]["modules"]
    slow = [x for x in m if x["rated"] and x["runs"] and x["runs"] < x["rated"]]
    if slow:
        out.append("RAM runs at %d MT/s, the modules are rated for %d. Turn the memory profile (XMP / DOCP / EXPO) on in the BIOS." % (slow[0]["runs"], slow[0]["rated"]))
    if len(m) == 1:
        out.append("One RAM module: single channel, about half the memory bandwidth. Two modules in the right slots double it.")
    c = f["cpu"]
    if c["avx2"] is False:
        out.append("The CPU has no AVX2: the host kernels of bun-engine need it.")
    if c["governor"] == "powersave" and not (c["driver"] or "").endswith(("pstate", "pstate-epp")):
        out.append("CPU governor powersave: set it to performance or schedutil.")
    if (f["numa_nodes"] or 1) > 1:
        out.append("%d memory nodes: pin the server to one of them or interleave its memory (numactl)." % f["numa_nodes"])
    translating = sorted(set(f.get("iommu") or ()) & {"DMA", "DMA-FQ"})
    if translating:  # research_notes/rustingstrata_three_cards/08-files-and-machine.md: 7.7-9.2 GB/s to a card, 12.3 with iommu=pt
        out.append("The IOMMU translates every copy to a card (%s). On another PC prompts were read about 30 %% faster with iommu=pt on the kernel command line; "
                   "that changes the system, so ask its owner first." % ", ".join(translating))
    for g in f["gpus"]:
        if (g["temp"] or 0) > 80:
            out.append("%s is at %d C: check its cooling." % (g["name"], g["temp"]))
        if (g.get("used") or 0) > 300:  # an expert of Qwen4 UD-IQ3_XXS takes about 1.4 MB
            out.append("%s: %d MiB of its memory are in use. If no engine runs now, that is a desktop or a browser, and a model has that much less: about %d experts of Qwen4 "
                       "fewer fit on the card." % (g["name"], g["used"], g["used"] * 0.72))
    for chip, t in f["temperatures"].items():
        limit = 70 if chip == "nvme" else 85
        if t > limit:
            out.append("%s is at %d C (more than %d): check the cooling." % (chip, t, limit))
    if f["free_disk_gib"] < 30 and not speed:
        out.append("%.0f GiB free where the models go: a download may not fit (Qwen4 UD-IQ3_XXS is about 28 GB)." % f["free_disk_gib"])
    return out


def show(f):
    value = lambda x: "unknown" if x is None else x
    c, m = f["cpu"], f["memory"]
    print("mainboard : %s (BIOS %s)" % (value(f["board"]), value(f["bios"])))
    print("CPU       : %s, %s cores, %s threads, governor %s" % (value(c["model"]), value(c["cores"]), value(c["threads"]), value(c["governor"])))
    mods = ", ".join("%d GiB at %s MT/s" % (x["gib"], "%d" % x["runs"] if x["runs"] else "?") for x in m["modules"])
    print("RAM       : %s, swap %.0f GiB; modules: %s" % ("%.0f GiB" % m["gib"] if m["gib"] else "unknown", m["swap_gib"], mods or "unknown (udevadm says nothing)"))
    print("NUMA      : %s node(s)" % value(f["numa_nodes"]))
    kinds = f.get("iommu") or []
    print("IOMMU     : %s" % ("translates what goes to a card (%s)" % ", ".join(kinds) if set(kinds) & {"DMA", "DMA-FQ"} else "passes it through" if kinds else "off, or unknown"))
    names = {g["address"]: g for g in f["gpus"]}
    for d in f["pci"]:
        g = names.get(d["address"].lower()[-12:])
        label = {"gpu": "GPU", "fpga": "FPGA", "nvme": "NVMe"}[d["kind"]]
        print("%-10s: %s%s; now %s, at best %s" % (label, d["address"], " %s, %d MiB, %d C" % (g["name"], g["mib"] or 0, g["temp"] or 0) if g else "",
                                                  describe_link(d["link"]["current_link_speed"], d["link"]["current_link_width"]),
                                                  describe_link(best(d, "speed"), best(d, "width"))))
    if not any(d["kind"] == "gpu" for d in f["pci"]):
        print("GPU       : none found")
    print("sensors   : %s" % (", ".join("%s %d C" % x for x in f["temperatures"].items()) or "unknown"))
    print("free disk : %.0f GiB" % f["free_disk_gib"])
    found = limits(f)
    print("\n".join(["", "limits:"] + ["- " + x for x in found]) if found else "\nno limit found (a GPU's link slows down while it idles; that is normal)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="everything as JSON, the limits too")
    o = ap.parse_args()
    facts = collect()
    if o.json:
        print(json.dumps(dict(facts, limits=limits(facts)), indent=1))
    else:
        show(facts)
