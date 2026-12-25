# Mehr Bandbreite kostet das Zehnfache

> **Note (2026-12-25):** the priority is now [3-bit models](../docs/decisions/0008-three-bit-first.md). This is an earlier record; its findings and numbers are unchanged and apply to the setup it names.

**Stand: 23.12.2026. Alle Preise sind Angebotspreise (Asking Prices) von eBay und Händlern, keine Verkaufspreise. Verkaufsdaten waren nicht abrufbar.** Stärkere Karten als die Microsoft FPGA 1768 (Arria 10, ~36 GB/s) gibt es gebraucht, aber nicht günstig. Die Alveo U200/U250 liefert mit vier DDR4-Kanälen **77 GB/s** (rund 2x) bei 64 GB Speicher; Angebote liegen bei **ca. 2.500 bis 9.000 USD**. Die Alveo U50 (HBM2) bringt nominal **201 GB/s** (rund 5,6x), kostet **ca. 2.900 bis 3.700 USD**, hat aber nur 8 GB. Die U55C (16 GB HBM, 460 GB/s) wurde für 2.999,99 USD gefunden, war aber ausverkauft. Dein Modell (23,5 GB) passt auf keine einzelne HBM-Karte. Ob die Karten in deinen R630 passen, ist nicht belegt, und die Vivado-Lizenzfrage ist ungeklärt. Mein Fazit: Die Arria-10-Karte für 100 bis 200 USD bleibt das beste Preis-Leistungs-Verhältnis. Ein Upgrade lohnt sich erst mit Plan für Host und Lizenz.

## DDR4-Karten: doppelte Bandbreite zum 10- bis 20-fachen Preis

Die **Alveo U200/U250** hat PCIe Gen3 x16, 64 GB DDR4 und 77 GB/s ([AMD DS962](https://docs.amd.com/r/en-US/ds962-u200-u250/Alveo-Product-Details)). Eigenes Gegenstück zur Arria-10-Karte: Die ist bei [The Server Store](https://parts.theserverstore.com/collections/vendors?q=Microsoft) für 199 USD gelistet, bei eBay teils ab ca. 99 USD ([eBay](https://www.ebay.com/shop/microsoft-fpga?_nkw=microsoft+fpga)). U200-Angebote im Dezember 2026: 9.000 USD ([Item](https://www.ebay.com/itm/318398579664)), 8.500 USD ([Item](https://www.ebay.com/itm/165293579598)), 5.200 USD ([Produktseite](https://www.ebay.com/p/28058990956)); eine Shopseite zeigt Spannen ab 2.499 USD, für die U250 2.600 und 4.700 USD ([eBay-Shop](https://www.ebay.com/shop/xilinx-alveo?_nkw=xilinx+alveo)). Welcher Preis zu welcher Karte gehört, ist dort nicht eindeutig. Ein 100-USD-Kommentar auf Reddit ist vier Jahre alt und keine Transaktion ([r/FPGA, 2022](https://www.reddit.com/r/FPGA/comments/ycptu4/i_have_roughly_20x_xilinx_u200s_and_dont_know/)). Pro GB/s ergibt das grob 32 bis 68 USD (eigene Rechnung) gegenüber 3 bis 6 USD bei der Arria-10-Karte.

Die Intel Stratix 10 D5005 hat 32 GB DDR4; angeboten für 2.999,99 USD ([eBay](https://www.ebay.com/shop/stratix-fpga?_nkw=stratix+fpga)), Händler neu 7.317 EUR ohne MwSt. ([smicro.eu](https://smicro.eu/intel-fpga-pac-stratix-10-sx-d5005-darby-creek-2)). Die VCU1525 (VU9P) taucht gebraucht auf, der Preis war nicht verlässlich lesbar ([eBay](https://www.ebay.com/itm/365811134432)). Kanalzahl und Bandbreite von D5005 und VCU1525 sind nicht belegt. Unter ca. 1.000 USD wurde keine Karte mit 2 bis 4 DDR4-Kanälen gefunden.

## HBM-Karten: 5- bis 13-fache Bandbreite, aber zu wenig Kapazität

| Karte | HBM | Bandbreite | Angebot (Dez. 2026) |
|---|---|---|---|
| Alveo U50 | 8 GB | nominal 201 GB/s (316 Spitze) | 2.899 bis 3.699,99 USD |
| Alveo U55C | 16 GB | 460 GB/s | 2.999,99 USD, ausverkauft |
| Alveo U280 | 8 GB + 32 GB DDR4 | 460 GB/s (DDR4 nur 38) | kein gebrauchter Preis belegt |

Quellen: [AMD DS965 (U50)](https://docs.amd.com/r/en-US/ds965-u50/Product-Details), [used.forsale](https://www.used.forsale/xilinx), [AMD U55C](https://www.amd.com/en/products/accelerators/alveo/u55c/a-u55c-p00g-pq-g.html), [pcserverandparts](https://pcserverandparts.com/xilinx-alveo-u55c-16gb-hbm-pcie-fpga-data-center-accelerator-card-2x-100g-qsfp28-passive-cooling-used-a-u55c), [AMD DS963 (U280)](https://www.mouser.com/datasheet/2/903/ds963_u280-1595425.pdf). Ein eBay.de-Eintrag zeigte für eine U280 11.900 EUR, vermutlich Neuware; der Zustand ist unklar ([eBay.de](https://www.ebay.de/itm/395966101346)). Zur Bittware 520N-MX (Stratix 10 MX) gibt es weder Specs noch Preise.

Der Haken ist die Kapazität. Für 23,5 GB bräuchte man 3 U50/U280 oder 2 U55C, also rund 6.000 USD und mehr zu Angebotspreisen, plus Kommunikation zwischen den Karten. Rechnerisch (nur Arithmetik, ohne Effizienz): bei 2,3 GB pro Token ergibt die aktuelle Karte ca. 16 Token/s, die U50 höchstens ca. 87 und U55C/U280 höchstens ca. 200. Das gilt nur, wenn die 2,3 GB wirklich im HBM liegen. Streaming über PCIe wäre deutlich langsamer. Ob die 2,3 GB dense oder MoE-aktiv sind, ist offen.

## Fit im R630: nicht belegt, eher problematisch

Für den R630 wurde **keine** Kompatibilitätsquelle gefunden. Die U200/U250 ist passiv, Full-Height, 3/4-lang und ca. 215 W ([AMD DS962](https://docs.amd.com/r/en-US/ds962-u200-u250/Alveo-Product-Details)). Die U280 braucht 215 W mit 150 W Zusatzstrom und zwingend Zwangsbelüftung ([DS963](https://www.mouser.com/datasheet/2/903/ds963_u280-1595425.pdf)). Die U55C braucht 150 W und einen 8-Pin-Stecker; die U50 nur 75 W und ist Half-Height ([DS965](https://docs.amd.com/r/en-US/ds965-u50/Product-Details)). Meine Einschätzung (unbelegt): In den Low-Profile-Risern eines 1U-R630 passt am ehesten die U50; die anderen sind eher etwas für 2U (z. B. R730) oder eine Workstation. Stromversorgung und Kühlung im R630 sind ungeprüft. Läuft ein x16-Slot nur mit x8, halbiert sich die Host-Bandbreite.

## Lizenz und Portierung: bei Xilinx wartet ein Zusatzaufwand

Seit Vivado 2026.1 gibt es Stufen; die kostenlose BASIC-Stufe enthält **kein** Virtex UltraScale+ (VU9P, VU13P, HBM-Typen). CORE kostet **1.200 USD pro Jahr** ([AMD Lizenzoptionen](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/vivado/vivado-licensing-options.html)). Ein kostenloses Alveo-Jahr existiert, nennt aber nur V80, U55C, U45N, X3522PV, U50 und VCK5000; U200, U250 und U280 stehen nicht dabei ([Vivado for Alveo](https://www.amd.com/en/products/accelerators/alveo/vivado-for-alveo.html)). Die FAQ spricht dagegen von "allen Alveo-Geräten" und richtet sich an Käufer neuer Karten ([AMD FAQ](https://www.amd.com/en/products/software/adaptive-socs-and-fpgas/licensing-faq.html)). **Die Zuordnung ist unbestätigt**; ob Gebrauchtkäufer die Lizenz bekommen, ist offen (eigene Vermutung: eher nein). Vor dem Kauf bei AMD nachfragen. Bei Intel bleibt die Arria 10 in Quartus Standard und Pro möglich, Stratix 10 braucht Pro ([Intel](https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2023-11/quartus-prime-comparison-infographic.pdf)); Preise wurden nicht gefunden.

Ein Wechsel zu Xilinx heißt: DSP-Primitive, PCIe-Anbindung und Speichercontroller neu schreiben. Das ist meine Schätzung, nicht belegt: grob 4 bis 9 Wochen, bei HBM eher mehr. Entwickeln und Flashen braucht JTAG per USB; Custom-XDMA-Designs zeigten auf der U250 Enumerationsprobleme beim Booten ([FireSim-Thread](https://groups.google.com/g/firesim/c/RSmeIDAdlHc)). Ein dokumentiertes VFIO-Projekt auf diesen Karten wurde nicht gefunden.

## Fazit

Die Bandbreite pro Euro ist bei den gebrauchten Alternativen schlechter als bei deiner jetzigen Karte; man kauft Kapazität und Tempo, nicht Effizienz. Der interessanteste Kandidat ist die U55C (16 GB, 460 GB/s, 150 W), sobald sie lieferbar ist, weil zwei Stück das 23,5-GB-Modell fassen würden. Ein Zwischenschritt ist eine einzelne U50 zum Testen, falls der Host passt.

**Offene Punkte:** keine Verkaufspreise, keine EUR-Preise, R630-Passform ungeprüft, Lizenzzuordnung für U200/U250/U280 unbestätigt, U280-Gebrauchtpreis und Bittware-520N-MX-Daten fehlen. Prüfe vor jedem Kauf Passform, Netzteil und Lizenz.
