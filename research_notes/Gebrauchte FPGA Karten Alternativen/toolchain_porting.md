# Toolchain, licensing, VFIO suitability and porting effort: used Alveo/VCU1525 vs Intel Arria 10 / Stratix 10 cards

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

(Status: research as of 2026-12-23. About 14 tool calls. Several AMD doc pages were only reachable through the fetch tool's summarizer, so exact wording and tables should be re-verified before purchase decisions.)

## Vivado free/WebPACK vs paid licence: which Alveo / VU9P / VU13P / U280 devices need a paid licence, price, free options?

### Takeaway
Since Vivado 2026.1 the old free "Standard/WebPACK" edition is replaced by a tiered model (BASIC free, CORE, PRO, ENTERPRISE, GOLD). Virtex UltraScale+ (VU9P, VU13P, VU37P/HBM) is NOT in the free BASIC tier, so you need at least CORE ($1,200 per year), or a free Alveo-tier licence (new 2026.1 offer, but the sources conflict on whether it covers the older U200/U250/U280). Vivado 2025.2 and earlier did not require a licence for the free device list, but VU9P/VU13P were never in it.

### Cited Findings
- The 2026.1 tiers and prices are BASIC free (annual renewal), CORE $1,200 / $1,800, PRO $2,400 / $3,000, ENTERPRISE $4,395 / $5,495 (perpetual), GOLD $10,000 / $15,000 (perpetual). The page does not say which figure is node-locked and which is floating. The first is probably node-locked, which is my inference. — [AMD Vivado licensing options](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vivado/vivado-licensing-options.html)
- BASIC (free) covers 7 Series, Spartan US+, Artix US+, Kintex US+ (KU3P/KU5P only) and Zynq US+ ZU1 to ZU7. Virtex UltraScale+ is included only in CORE, PRO, ENTERPRISE and GOLD. — [AMD Vivado licensing options](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vivado/vivado-licensing-options.html)
- UG973 "Device Availability by Subscription Tier": Core, Pro and Enterprise/Gold support all Virtex UltraScale+ FPGA and HBM devices (VU9P, VU13P, VU37P). Basic lists "None". Alveo cards are "supported through the dedicated Alveo tier only". — [UG973 Device Availability by Subscription Tier](https://docs.amd.com/r/en-US/ug973-vivado-release-notes-install-license/Device-Availability-by-Subscription-Tier) (summarised by fetch tool, so verify the wording)
- Licensing FAQ: Standard Edition in 2025.2 and earlier needs no licence. BASIC (2026.1+) is free but needs an annual licence file from the AMD licensing site. Only PRO, ENTERPRISE and GOLD support older Vivado versions. Opening an older design or DCP requires a valid tier licence. Subscriptions run one year and you cannot pay the difference to move up a tier. — [AMD licensing FAQ](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/licensing-faq.html)
- The same FAQ says buyers of Alveo accelerators get a free one-year subscription to a special Vivado Pro (Alveo tier) licence that supports all Alveo devices. US/US+ evaluation kits include CORE, and Versal kits include PRO. — [AMD licensing FAQ](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/licensing-faq.html)
- The "Vivado for Alveo" page says that from 2026.1, Alveo users get a free annual licence for Alveo targets. It is requested through the AMD Product Licensing page with a business email and company information. The listed cards are V80, U55C, U45N, X3522PV, U50 and VCK5000. U200, U250 and U280 are NOT named. An existing Enterprise or Gold licence also covers Alveo. — [Vivado for Alveo](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html); the FAQ and UG973 claim "all Alveo devices", so there is a conflict over whether the older cards are covered.
- Farnell lists a Vivado ML Enterprise floating licence part (EF-VIVADO-ENTER-FL) as a retail source — [Farnell](https://uk.farnell.com/xilinx/ef-vivado-enter-fl/vivado-ml-floating/dp/2780318). I did not extract its price.

### Inferences
- A used VU9P card (U200/U250, VCU1525 which is a VU9P board, or XUP-VV4 VU13P) needs a paid Vivado licence in 2026.1+. The cheapest is CORE at about $1,200 per year, or the free "Alveo tier" if AMD grants it for U200/U250/U280. That is uncertain, so ask AMD licensing before buying.
- A used card bought secondhand probably does not carry an Alveo-purchase entitlement. The free year is described for "buyers of Alveo accelerators" and requires business-verified registration, so a hobbyist may be refused. This is an inference, not confirmed.
- Safest free path: install Vivado 2025.2 or earlier. There, VU9P is outside the free list, so the device-locked synthesis/implementation would still need a licence. Possible workaround: an old evaluation or Enterprise licence. I did not find a verified free route for VU9P, so none is claimed.
- VCU1525 (VU9P) evaluation kit historically shipped with a device-locked Vivado licence voucher. A used kit's voucher is likely already redeemed. Not verified.

### Gaps
- No exact price/validity found for the Alveo-tier licence for U200/U250/U280 specifically.
- Whether a VU13P/VU9P design can still be built with a 2025.2 Standard install: not confirmed from an official page. UG973 2025.2 supported-devices page could not be fetched.
- U280 (VU37P with HBM) tier mapping is covered only by the generic "HBM devices" row.

## Quartus Pro licence for Stratix 10 / Agilex vs Arria 10

### Takeaway
Stratix 10 and Agilex need Quartus Prime Pro (paid). Arria 10 is supported in both Standard and Pro, which keeps the current Arria 10 project on a cheaper path. Lite is free but, as far as sources show, does not cover these families.

### Cited Findings
- Quartus Lite needs no licence key and costs nothing. Standard and Pro require a key and a purchase (fixed-node or floating), via distributors, one ordering code for both. — [Intel/Altera licensing docs](https://www.intel.com/content/www/us/en/docs/programmable/683472/25-1/types-of-fpga-software-licenses.html)
- Pro supports Agilex, Stratix 10, Arria 10 and Cyclone 10 GX. Standard lists Arria 10 but not Stratix 10 or Agilex. — [Quartus comparison infographic](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2023-11/quartus-prime-comparison-infographic.pdf)
- Intel community: Standard does not support Stratix 10, Pro does. — [Intel community thread](https://community.intel.com/t5/Intel-FPGA-Software-Installation/Upgrading-from-Quartus-Standard-License-to-Quartus-Pro-License/m-p/1369083)

### Inferences
- The project already uses Quartus Prime Pro 25.1 (per project AGENTS.md), so Stratix 10/Agilex would need no new edition, only possibly a licence that covers those device families (unverified). Moving to Stratix 10 forces Pro and a changed IP flow (Pro uses different PCIe/EMIF IP and Platform Designer flavour).

### Gaps
- No Quartus Pro/Standard prices found (the pages only point to distributors). My memory of Pro at roughly $3k to $4k per year is unverified and not citable.
- Used Stratix 10/Agilex card availability and pricing not covered here.

## VFIO on Linux with custom bitstream (XDMA, QDMA, no vendor shell): JTAG, flash, shell requirement, cable

### Takeaway
Custom XDMA bitstreams work on Alveo-class cards, but with caveats: a USB JTAG path (a cable or the card's own FTDI USB port) is effectively required to develop and flash, boot-time PCIe enumeration is fragile, and drivers are normally the XDMA character-device driver rather than VFIO. I found no documented working VFIO project for these cards; VFIO should work in principle since the device is a plain PCIe endpoint, which is my inference.

### Cited Findings
- U200/U250 config: Quad SPI flash at power-up (mode pins hardwired to master SPI) and JTAG over the card's USB port, always available. Warning: if a JTAG cable is plugged in, QSPI configuration might not occur. — [UG1289 device configuration](https://docs.amd.com/r/en-US/ug1289-u200-u250-reconfig-accel/UltraScale-Device-Configuration)
- Alveo debug guide: U200/U250/U280 use a JTAG cable to a debug machine with Vivado Hardware Manager. U50/U55C need an Alveo Programming Cable. A card can be reverted to the golden image (AR 71757). On cold boot the FPGA is programmed while BIOS boots, a warm boot can re-enumerate PCIe. — [Alveo Debug Guide](https://xilinx.github.io/Alveo-Cards/master/debugging/build/html/docs/common-steps.html)
- FireSim users on U250 with a custom XDMA MCS: card missing from lspci; a boot race between the JTAG serial controller and PCIe bring-up (one user needed four USB cables); unload xocl/xclmgmt, load community xdma/xvsec drivers; programming the bitfile in Hardware Manager before reboot made it appear reliably; don't power down once enumerated; wrong bitstream version was one cause. — [FireSim group thread](https://groups.google.com/g/firesim/c/RSmeIDAdlHc)
- Innova-2 Flex (KU15P) custom design: host access via /dev/xdma0_h2c_0 and c2h_0 character devices (not VFIO), about 100 us transfer latency; Xilinx DPU RTL is encrypted and needs external memory. VFIO not mentioned. — [NVIDIA forum](https://forums.developer.nvidia.com/t/innova-2-flex-for-ai/254740)
- AWS publishes an F1-on-U200 flow (U200 migrated to F1 HDK), showing U200 is usable for custom RTL with its own shell. — [aws-fpga-f1-u200](https://github.com/aws/aws-fpga-f1-u200)
- OpenNIC shell is the open XDMA/QDMA-based reference shell for Alveo (U50/U55C, and older cards via forks). — [Vivado for Alveo](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html)

### Inferences
- "No shell" is feasible: write your own top level with XDMA (or QDMA) IP and the XDC for the card (AMD provides U200/U250 XDC files). You then flash an MCS to the QSPI so the card enumerates at boot, with Vivado over USB JTAG for the first flash.
- For VFIO: bind the endpoint to vfio-pci and mmap BARs from user space. XDMA IP's bridge registers are BAR-mapped, so a user-space driver is plausible, but you lose the Xilinx dma_ip_drivers convenience. Not verified by any project I found.
- Intel Arria 10 cards already use Quartus Avalon-MM PCIe hard IP; the Linux side would need to be rewritten (register map, DMA descriptors) for XDMA, which is non-trivial but small relative to the compute engine.
- Passive U200/U250/U280 cards need server airflow (a practical risk, not sourced).

### Gaps
- No concrete GitHub project demonstrating Alveo plus VFIO plus custom bitstream found.
- Whether the onboard FTDI USB-JTAG alone (without a separate cable) suffices on used cards: the guide says "JTAG cable" for U200/U250/U280 but UG1289 mentions a USB JTAG port, so details unclear.
- Satellite controller / card-management firmware behaviour with a non-Xilinx bitstream on used cards not confirmed. Reports suggest it stays alive on its own, but unverified.
- Intel side (Arria 10/Stratix 10 card VFIO and programmer needs: USB Blaster) not researched in depth.

## Effort to port SystemVerilog RTL from Arria 10 (twentynm_mac, Intel PCIe hard IP, EMIF) to Xilinx (DSP48, XDMA, MIG/HBM)

### Takeaway
The pure datapath (matrix-vector engine, control FSMs) ports with moderate effort. The three vendor-specific pieces (DSP primitives, PCIe hard IP wrapper, memory controller) must be rewritten. I found no source that quantifies the person-weeks; the estimate below is mine.

### Cited Findings
- Xilinx's INT8 optimisation technique packs two INT8 multiplies in one DSP (shared operand) on UltraScale/UltraScale+ DSP48E2. — [Edge AI Vision: Deep Learning with INT8 Optimization on Xilinx Devices](https://www.edge-ai-vision.com/2016/11/deep-learning-with-int8-optimization-on-xilinx-devices/)
- Intel white paper on low-precision inference on FPGAs covers Arria 10/Stratix 10 variable-precision DSP modes. — [Intel low-precision white paper](https://ark.intel.com/content/dam/www/central-libraries/us/en/documents/low-precision-networks-for-efficient-inference-on-fpgas-white-paper.pdf)
- XDMA/QDMA plus MIG DDR4 or HBM controller are the standard Vivado IP blocks; the U200/U250 platform docs describe Gen3 x16 XDMA platforms. — [UG1120 U250 XDMA platform](https://docs.amd.com/r/en-US/ug1120-alveo-platforms/U250-Gen3x16-XDMA-2_1-Platform)

### Inferences
- DSP: twentynm_mac primitive instances must be replaced with DSP48E2 (27x18 multiplier, 48-bit accumulator, 96-bit pre-adder path) via inference or the DSP48E2 primitive. Arria 10 is 18x19/27x27; ratios differ, so packing and pipeline depth change. A generic RTL wrapper (`mac` module with a vendor-specific implementation) is the cleanest approach. Roughly 1 to 3 weeks including timing closure (my estimate).
- PCIe: Arria 10 Avalon-ST/MM hard IP to XDMA (AXI4-MM/AXI-Lite/AXI-Stream) means new bridge logic, new descriptor handling and a new Linux driver. Estimate 1 to 2 weeks.
- Memory: EMIF (Avalon-MM) to MIG DDR4 (AXI4) or HBM (AXI, U280/VU37P, 32 pseudo-channels). Bigger change if the engine currently depends on Avalon burst semantics. HBM on U280 offers far higher bandwidth but needs channel-striping logic and a different memory layout, which is where speed gains for LLM weight streaming would come from. Estimate 2 to 4 weeks.
- Qualitative: cards with HBM (U280, VU37P) give the largest benefit for a weight-streaming engine; U200/U250/VCU1525 use DDR4 (4 channels).
- Quartus to Vivado: constraints (SDC to XDC), build scripts and simulation setup also change.

### Gaps
- No published case study of an Arria 10 to UltraScale+ port with effort numbers.
- Details of current project's RTL size and primitive usage unknown to me, so estimates are generic.
- Used-card prices (eBay listings seen: U200 and U250 on ebay.de/ebay.com) were not extracted; no reliable price table.
