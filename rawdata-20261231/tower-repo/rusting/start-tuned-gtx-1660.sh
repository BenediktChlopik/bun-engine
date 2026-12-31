#!/usr/bin/env bash
# written by bin/bun-engine rusting tune: writes 34.9, reads 510, writes 29.0 behind the long prompt, reads the long prompt at 468 tok/s   (card: NVIDIA GeForce GTX 1660)   (patches up to 60)
Q4_HOST=0.0.0.0 exec /work/repo/bin/bun-engine rusting run --chunk dynamic --set STRATA_CHUNK_MAX=4096 --set STRATA_KV_BLOCK_CACHE=85 "$@"
