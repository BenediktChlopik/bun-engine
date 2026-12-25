# Firecrawl searches (2026-12-25)

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

## Catapult v3 board reverse engineering — https://github.com/tow3rs/catapult-v3-smartnic-re
- 10AXF40GAA (Arria 10), 4.5 GB usable DDR4 in two 72-bit channels, two PCIe Gen3 x8 to the FPGA, one QSFP+ to the FPGA via retimer.
- QSFP tested between two boards with the Superlite II demo protocol (not Ethernet). FPGA link to the on-board Mellanox NIC could not be established.
## ServeTheHome thread — https://forums.servethehome.com/index.php?threads/microsoft-1768-fpga-catapult-v3-for-azure-50-40eur.56797/
- Board under 50 USD; a poster puts it at about 1.3-1.5 TFLOPS FP32, another says a GTX 1650 beats it on pure compute (forum opinions).
## Related MoE offloading papers (excerpts only, not read in full)
- https://arxiv.org/html/2611.10219v1 AdaOffload: overlap next-layer expert prefetch with GPU compute for long prefills, hybrid execution for short ones.
- https://arxiv.org/html/2512.16473v1 CPU computes missing experts while they are fetched to the GPU cache.
