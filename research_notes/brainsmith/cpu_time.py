#!/usr/bin/env python3
"""Time sentence embeddings of a MiniLM-sized BERT on this machine's CPU.

The weights are random: the compute cost is that of all-MiniLM-L6-v2 (6 layers, hidden 384, 12 heads, intermediate 1536),
the output is meaningless. Needs torch and transformers. Usage: cpu_time.py [threads [batch]]
"""
import statistics
import sys
import time

import torch
from transformers import BertConfig, BertModel

if len(sys.argv) > 1:
    torch.set_num_threads(int(sys.argv[1]))
model = BertModel(BertConfig(hidden_size=384, num_hidden_layers=6, num_attention_heads=12,
                             intermediate_size=1536), add_pooling_layer=False).eval()
batch = int(sys.argv[2]) if len(sys.argv) > 2 else 1
ids = torch.randint(1000, 30000, (batch, 128))
times = []
with torch.inference_mode():
    for i in range(5 + max(20, 100 // batch)):
        start = time.perf_counter()
        model(ids).last_hidden_state.mean(dim=1)
        if i >= 5:  # warm-up
            times.append(time.perf_counter() - start)
ms = statistics.median(times) * 1000
print(f"{torch.get_num_threads()} threads, 128 tokens, batch {batch}: median {ms:.1f} ms, {1000 * batch / ms:.0f} embeddings/s")
