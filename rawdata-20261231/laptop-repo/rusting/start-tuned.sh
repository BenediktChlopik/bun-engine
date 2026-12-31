#!/usr/bin/env bash
# written by bin/bun-engine rusting tune: writes 42.9, reads 552, writes 32.5 behind the long prompt, reads the long prompt at 748 tok/s   (card: NVIDIA GeForce RTX 2060)   (patches up to 60)
 exec /home/gredo11/src/bun-engine/bin/bun-engine rusting run --set STRATA_QSA_TC=1 "$@"
