#!/usr/bin/env python3
"""draft_layer.py MODEL.gguf: prints the number of the MTP draft layer and the MiB of its experts; exit code 1 without one"""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import script_folders  # noqa: E402,F401  every folder of scripts/ is on the import path from here on (scripts/script_folders.py)
from cluster import read_model  # noqa: E402

n_all, n_trunk, experts = read_model(sys.argv[1])
if n_all == n_trunk:
    sys.exit(1)
print(n_trunk, int(sum(experts[il][0] for il in range(n_trunk, n_all))) + 1)
