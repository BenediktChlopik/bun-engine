#!/usr/bin/env bash
# written by bin/bun-engine rusting tune: writes 15.4, reads 283, writes 19.2 behind the long prompt, reads the long prompt at 817 tok/s   (card: NVIDIA GeForce RTX 3060)   (patches up to 60)
Q4_MODELS=/mnt/steamlib/bantam/models/unsloth exec /home/gredo11/src/bun-engine/bin/bun-engine rusting run --chunk dynamic --mtp 2 --bridge --set STRATA_PF_LEND=0 --set STRATA_LEND_PREFILL=1 --set STRATA_CARD_KV_GROW=1 "$@"
