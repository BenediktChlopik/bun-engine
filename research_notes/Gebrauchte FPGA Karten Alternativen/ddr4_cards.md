# Used DDR4 FPGA PCIe cards stronger than Microsoft Arria 10 (4 GB DDR4, ~36 GB/s) - as of 2026-12-23

> **Note (2026-12-25):** the priority is now [3-bit models](../../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

## Which cards give clearly more bandwidth than 36 GB/s at low used price (per GB/s)?

### Takeaway
Alveo U200/U250 (4x DDR4-2400, 77 GB/s, 64 GB) are the clear step up, about 2x bandwidth. Used eBay asks in Dec 2026 are mostly thousands of USD, so EUR/USD per GB/s is far worse than the ~USD 100-200 Arria 10 cards. The only "cheap" U200 data point is old (Reddit, 2022, a ~USD 100 offer), not a current market price. Sold-listing data was not retrievable, so these are asking prices.

### Cited Findings
- Alveo U200/U250: PCIe Gen3 x16, 64 GB DDR4, 77 GB/s total bandwidth, DDR4 max rate 2400 (4 channels) — [AMD DS962 U200/U250](https://docs.amd.com/r/en-US/ds962-u200-u250/Alveo-Product-Details); [Mouser copy of datasheet](https://www.mouser.lt/pdfDocs/u200-u250ds.pdf); user notes "using all four DDR4 channels" in [Chester-Gillon gist](https://gist.github.com/Chester-Gillon/b3b5b3a91d734807e4e739d3fc2b0fa8)
- U200 eBay asking prices seen Dec 2026 (listing snippets, not sold prices): USD 9,000 or best offer ([item 318398579664](https://www.ebay.com/itm/318398579664)); USD 8,500 ([item 165293579598](https://www.ebay.com/itm/165293579598)); USD 5,200 used, free shipping ([eBay product page](https://www.ebay.com/p/28058990956)); one shop page shows a range from USD 2,499 up to 8,500 ([eBay shop page](https://www.ebay.com/shop/xilinx-alveo?_nkw=xilinx+alveo)). Rough USD per GB/s: 2,499/77 = ~32; 5,200/77 = ~68 (my arithmetic).
- U250 asking prices: USD 4,700 and USD 2,600 on the same shop page ([eBay shop](https://www.ebay.com/shop/xilinx-alveo?_nkw=xilinx+alveo)); which price belongs to which item is not certain from the snippet.
- U200 "refurbished" passive A-U200-P64G is also listed by IT reseller ITCreations (quote-only, no price shown) — [ITCreations](https://www.itcreations.com/product/151603)
- Reddit r/FPGA (2022): someone with ~20 never-used U200s (ex-Ethereum mining idea); a commenter says they'd "buy one for $100" and that boards don't sell well on eBay — [r/FPGA thread](https://www.reddit.com/r/FPGA/comments/ycptu4/i_have_roughly_20x_xilinx_u200s_and_dont_know/). Price is a comment, not a transaction, and is 4 years old.
- Intel PAC Stratix 10 SX D5005: 32 GB DDR4; reseller price EUR 7,317 ex VAT (new/reseller) — [smicro.eu](https://smicro.eu/intel-fpga-pac-stratix-10-sx-d5005-darby-creek-2). eBay D5005 listings: USD 2,999.99 or best offer ([eBay Stratix shop](https://www.ebay.com/shop/stratix-fpga?_nkw=stratix+fpga)); one R0X82A (HPE D5005) listing was "was $7,500" ([eBay item 336488250344](https://www.ebay.com/itm/336488250344)).
- VCU1525 (VU9P, PCIe Gen3 x16) is listed used ("good") on eBay by a low-feedback seller (50% positive, 18 sold) — [eBay item 365811134432](https://www.ebay.com/itm/365811134432). I could not extract the item price reliably from the page. Another listing is "VU9P FPGA BCU1525 SQRL (64GB DDR4 optional)" — [eBay item 336414618157](https://www.ebay.com/itm/336414618157).
- Cheap sub-USD-200 DDR4 boards, but with small memory: Microsoft Catapult v3 "Longs Peak" Arria 10 with 4 GB DDR4 at USD 199 (The Server Store) — [theserverstore.com](https://parts.theserverstore.com/collections/vendors?q=Microsoft); eBay "Microsoft FPGA ... ARRIA10" Pre-Owned USD 98.80 (China, +3 shipping) and USD 154.88 - USD 199.99 — [eBay search page, Dec 2026](https://www.ebay.com/shop/microsoft-fpga?_nkw=microsoft+fpga); blog buyer paid USD 150 — [devops.lol](https://www.devops.lol/used-fpga-boards/). These are the user's current-class card, i.e. no gain.
- Gidel HawkEye Arria 10 with 4 GB DDR4 about USD 100 — [devops.lol](https://www.devops.lol/used-fpga-boards/); [eBay FPGA card shop](https://www.ebay.com/shop/fpga-card?_nkw=fpga+card)
- Older Microsoft Stratix V cards (X930613-001) at ~USD 13 are DDR3-era, not relevant for DDR4 bandwidth — [eBay item 326168074933](https://www.ebay.com/itm/326168074933)
- Reddit advice: for PCIe FPGA you want Gen3 x16 with QSFP28; "an alveo board like a u50 or u200" — [r/FPGA](https://www.reddit.com/r/FPGA/comments/1typ1r8/is_this_the_cheapest_and_best_pcie_fpga_board/). Note U50 uses HBM2 (8 GB, not DDR4), outside this brief.

### Inferences
- Cost per GB/s is lowest for the ~USD 100-200 Arria 10 class (~3-6 USD per GB/s at 36 GB/s) but that is the baseline; U200/U250 gives 2.1x bandwidth at roughly 10-20x the price.
- D5005 and VCU1525 (4x DDR4 channels is my recollection from training data; not verified in this session) would likely land at similar ~77 GB/s, but D5005 costs more than U200 on eBay.
- Alveo prices on eBay have wide spread; patience/best-offer likely needed. Realistic target might be USD 1,500-2,500 for U200 (speculation, not sourced).

### Gaps
- No eBay sold-listing data (page not retrievable via tools); so no real transaction prices.
- No EUR prices (eBay.de/.fr not queried); no Bittware 520N/XUP, Napatech or Mellanox/FPGA smart NIC price or spec found.
- VCU1525 price unverified.

## Do cards with 2-4 DDR4 channels exist and what do they cost used in 2026?

### Takeaway
Yes: U200/U250 (4 channels, 64 GB, 77 GB/s) and D5005 (32 GB DDR4). Used asking prices in Dec 2026: roughly USD 2.5k-9k (U200), USD 2.6-4.7k (U250), USD 3k+ (D5005).

### Cited Findings
- See previous section for specs and prices of U200/U250/D5005.
- Active-cooled U200 variant "A-U200-A64G" exists alongside passive "P64G" — [AMD](https://www.amd.com/en/products/accelerators/alveo/u200/a-u200-a64g-pq-g.html); [eBay item 860148386879 listing title](https://www.ebay.com/shop/xilinx-alveo-u50?_nkw=xilinx+alveo+u50)
- U200 total off-chip bandwidth: 77 GB/s, internal SRAM 35 MB — [AMD](https://www.amd.com/en/products/accelerators/alveo/u200/a-u200-a64g-pq-g.html)

### Inferences
- No 2-4-channel DDR4 card was found below ~USD 1,000 in this search.

### Gaps
- Channel count of D5005 and VCU1525 not confirmed from a fetched source.

## Fit in Dell PowerEdge R630 (Gen3, LP/FH slots, passive airflow)?

### Takeaway
Electrically fine (Gen3 x16 cards work in x16 slots; Alveo is Gen3 x16). Physically and thermally uncertain: I found no source confirming U200/U250 in an R630. Passive Alveo cards are 3/4-length, full-height, dual-slot, 215 W-class and need server-grade front-to-back airflow.

### Cited Findings
- U200/U250 card power: "The 215W PCIe CEM ..." (truncated snippet) — [AMD DS962](https://docs.amd.com/r/en-US/ds962-u200-u250/Alveo-Product-Details)
- Passive version, full height, 3/4 length — [Alveo selection guide mirror](https://datasheet.sisoog.com/file/zmedia/dex/a5c886139b479734354f9a8cd946ba61_alveo-product-selection-guide.pdf)
- Datasheet: Alveo U200 "Passive Form Factor, ... Active Full Height, 3/4 Length" — same source (snippet garbled).

### Inferences
- R630 (1U) riser slots are low-profile; a full-height dual-slot Alveo likely will not fit in a standard R630 riser (from general knowledge, not verified). A 2U server (R730) or a workstation with proper airflow is the safer host; the Arria 10 Catapult card is what fits the user's current setup.
- 215 W exceeds typical R630 slot/riser power budget (75 W slot, needs 8-pin/aux power cable); the R630 offers only limited GPU power cables (unverified).

### Gaps
- No R630-specific compatibility reports found. No thermal tests found.
