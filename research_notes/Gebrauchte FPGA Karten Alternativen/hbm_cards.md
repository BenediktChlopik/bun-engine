# Used HBM2 FPGA accelerator cards (Alveo U50/U280/U55C, Stratix 10 MX) as upgrade over Arria 10 / DDR4 ~36 GB/s

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

## Which HBM cards are cheapest used, and bandwidth vs current card (Arria 10, ~36 GB/s, Gen3 x8)?

### Takeaway
The cheapest obtainable HBM card is the Alveo U50 (8 GB HBM2, 316 GB/s peak, nominal 201 GB/s), seen at roughly $2,900-3,700 listed (not sold) prices. That is about 5.5-9x the current card's bandwidth, but it is NOT cheap: no price under ~$2,900 for any HBM card was verified. Prices found are asking prices, not eBay sold prices (sold-listing data could not be retrieved).

### Cited Findings
- Alveo U50: 8 GB HBM2, 316 GB/s listed but flagged as peak in a non-PCIe-compliant setup; nominal 201 GB/s; HBM power capped at 10 W from the 3.3 V rail; 75 W card; half-height half-length, passive; 1x QSFP28; PCIe Gen3 x16 / Gen4 x8 (also dual x8 with bifurcation); resources 872K LUTs, 5,952 DSP, 640 UltraRAM — [AMD DS965](https://docs.amd.com/r/en-US/ds965-u50/Product-Details) (fetched 2026-12-22)
- Alveo U50 asking prices on aggregator used.forsale: $2,899.00, $3,400.00, $3,699.99 (three listings; aggregator of eBay-type listings, page undated, fetched Dec 2026) — [used.forsale](https://www.used.forsale/xilinx)
- Alveo U250 (DDR4 only, no HBM) $2,950 on same page; U25/U30 cheap ($156-413) but have no HBM — [used.forsale](https://www.used.forsale/xilinx)
- Alveo U55C: 16 GB HBM2, 460 GB/s, 150 W max (115 W typical), passive, single-slot full-height half-length, PCIe Gen3 x16 or dual Gen4 x8 — [AMD U55C page](https://www.amd.com/en/products/accelerators/alveo/u55c/a-u55c-p00g-pq-g.html)
- U55C used, $2,999.99 (marked down from $3,959.99), 90-day warranty, listed OUT OF STOCK, 1x 8-pin power — [pcserverandparts.com](https://pcserverandparts.com/xilinx-alveo-u55c-16gb-hbm-pcie-fpga-data-center-accelerator-card-2x-100g-qsfp28-passive-cooling-used-a-u55c) (retrieved Dec 2026)
- Alveo U280: 8 GB HBM2 at 460 GB/s plus 2x16 GB DDR4 (38 GB/s); 215 W total, 65 W from slot + 150 W AUX connector; active or passive; passive needs forced airflow — [AMD DS963 via Mouser](https://www.mouser.com/datasheet/2/903/ds963_u280-1595425.pdf)
- An eBay.de page for a U280 showed EUR 11,900 (likely new/retail; condition not stated; fetch tool attribution ambiguous) — [eBay.de U50 listing page](https://www.ebay.de/itm/395966101346). The U50 listing itself was "sold out".
- A used eBay "A-2020" Stratix 10 card (2x100G, DDR4, PCIe 3.0) ended at US $470 (Sep 28, 2026) — but it is DDR4, not HBM, so it is not an HBM option — [eBay](https://www.ebay.com/itm/316922425562)
- Bittware 520N-MX (Stratix 10 MX, HBM2) exists as a product; its page redirects to bittware-molex.com and is listed on an "obsolete" page — [Bittware](https://www.bittware.com/products/obsolete). Specs/prices not retrieved.

### Inferences
- Bandwidth vs current card (~36 GB/s): U50 nominal 201 GB/s ≈ 5.6x (peak 316 ≈ 8.8x); U55C/U280 460 GB/s ≈ 12.8x, if the design can actually use all 32 pseudo-channels (real-world efficiency typically lower; not sourced).
- Price-performance: U50 is the likely cheapest HBM entry; U55C gives 2x capacity for similar asking price ($3.0k vs $2.9-3.7k), so U55C looks better value if one turns up in stock.
- Cheap Alveo cards found (U25/U30) are useless for this because no HBM.
- Stratix 10 MX cards would likely be rarer/pricier than Alveo (inference, no price evidence).

### Gaps
- No eBay sold-listing prices (tool could not query sold filters); no ServeTheHome/Reddit price threads retrieved; no EUR prices for used U50/U55C.
- U280 used price not verified.
- Agilex M and Napatech HBM cards: not researched (no data found).
- Bittware 520N-MX specs and used price not obtained.

## HBM capacity vs LLM weight stream (23.5 GB model, ~2.3 GB/token)

### Takeaway
No single used HBM card holds 23.5 GB: U50/U280 have 8 GB, U55C 16 GB. The model would have to be split across cards, or stream from host/DDR4 (U280 has 32 GB DDR4 at 38 GB/s, no better than current), so HBM would only help for the hot ~2.3 GB/token slice if that is what is actually read per token.

### Cited Findings
- HBM capacities: U50 8 GB, U280 8 GB (+32 GB DDR4 @ 38 GB/s), U55C 16 GB — see sources above ([DS965](https://docs.amd.com/r/en-US/ds965-u50/Product-Details), [DS963](https://www.mouser.com/datasheet/2/903/ds963_u280-1595425.pdf), [AMD U55C](https://www.amd.com/en/products/accelerators/alveo/u55c/a-u55c-p00g-pq-g.html))

### Inferences
- If ~2.3 GB/token is read entirely from HBM: U50 at nominal 201 GB/s gives ~87 tokens/s upper bound, U55C/U280 at 460 GB/s ~200 tokens/s upper bound (arithmetic only; ignores efficiency, compute, and the fact 2.3 GB must be resident; current card: 36/2.3 ≈ 15.7 tok/s).
- 23.5 GB needs 3 U50/U280 or 2 U55C (16 GB each, 32 GB) just for capacity; multi-card cost ~$6k+ at asking prices and needs inter-card communication via PCIe (or QSFP28 100G on cards) -- a major design burden. If the model is MoE and only ~2.3 GB is active per token, expert weights still must reside somewhere fast.
- Weights streaming over PCIe Gen3 x16 (~12-13 GB/s practical, unsourced) would cap far below HBM rates, so residency is key.

### Gaps
- Whether the 2.3 GB/token figure is dense-active or MoE-active was not given; HBM real efficiency not sourced.

## Power/cooling and PCIe fit in a Dell R630

### Takeaway
U50 (75 W, slot-powered, half-height) and U55C (150 W, one 8-pin, full-height) are passive and need server-grade airflow; U280 (215 W, 150 W AUX) is hardest. R630 compatibility specifics were not sourced.

### Cited Findings
- U50: 75 W, passive, HHHL, PCIe Gen3 x16 — [DS965](https://docs.amd.com/r/en-US/ds965-u50/Product-Details)
- U55C: max 150 W, passive, single-slot FHHL; 1x 8-pin — [AMD](https://www.amd.com/en/products/accelerators/alveo/u55c/a-u55c-p00g-pq-g.html), [pcserverandparts](https://pcserverandparts.com/xilinx-alveo-u55c-16gb-hbm-pcie-fpga-data-center-accelerator-card-2x-100g-qsfp28-passive-cooling-used-a-u55c)
- U280: 215 W, passive needs forced airflow, not to be powered without it — [DS963](https://www.mouser.com/datasheet/2/903/ds963_u280-1595425.pdf)

### Inferences
- Gen3 x16 cards fit an R630 Gen3 slot; a x16 riser/slot availability and R630 low-profile riser (half-height cards fit U50 only) is an unsourced assumption: U50 (half-height) is the one most likely to fit R630 low-profile slots; U55C/U280 are full-height. The R630 is a 1U chassis so full-height cards need a riser to full-height slot; check.
- Wider note: current slot is Gen3 x8 -> a x16 card running in x8 would halve host bandwidth (not critical for on-card HBM).

### Gaps
- R630 PCIe power budget (75 W slot / auxiliary 8-pin availability) and thermal fit not verified.

## Toolchain and licensing (Vivado / Quartus), free edition support

### Takeaway
Evidence suggests the Alveo HBM devices are NOT covered by the free Vivado ML Standard edition; a user report says the U50's part cannot be targeted in free Vivado without a licence error, while board-based targeting (au50) worked. Treat as unconfirmed; verify before buying.

### Cited Findings
- AMD UG973 table: Virtex UltraScale+ HBM family availability "None" in Basic tier, "All" in Core/Pro/Enterprise tiers; the page does not mention "ML Standard" explicitly nor name XCU50/XCU280/XCU55C individually (so mapping is unconfirmed) — [UG973](https://docs.amd.com/r/en-US/ug973-vivado-release-notes-install-license/Device-Availability-by-Subscription-Tier)
- Blog on an Osprey ECU50 (U50-class): XCVU35P part can't be targeted in free Vivado (license error); targeting the board (au50) via board files works — [josephcarragher blog](https://josephcarragher.github.io/blogs/ecu50guide.html)
- AMD has a "Vivado for Alveo" page (suggests a dedicated licensing path for Alveo) — [AMD](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html) (content not read)
- Licensing options pages exist at [AMD licensing options](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vivado/vivado-licensing-options.html) (content not read; no EUR/USD licence price obtained)

### Inferences
- Alveo flow (Vitis/XRT with shells) likely avoids needing a paid Vivado licence for kernel work since the card's device licence is bundled with Alveo board tooling (unverified; the blog suggests board-target works). Custom RTL on HBM UltraScale+ may need a paid licence.
- Quartus side (Stratix 10 MX): Stratix 10 is not in Quartus Prime Lite; Standard/Pro licence is needed (from general knowledge; not sourced here).

### Gaps
- Exact licence cost, whether Vitis free covers Alveo, Quartus Pro price for Stratix 10 MX: not found.
