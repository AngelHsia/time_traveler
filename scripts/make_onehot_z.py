#!/usr/bin/env python3
"""Write emb/A_eraz_onehot_s0.npy: the 6-d one-hot decade code of every dataset-A clip (float32, manifest row order, decades 1960s..2010s;
all-zero row for the clips without a label). src/98_era_axis_lora.py standardises it on the training rows. On the full 1,290-row manifest the
file is byte-identical to the one used for the report (sha256 e327a70e036e0a72a76cf0c76833f75c4d3f4efbb597d7deaff0f4b87c8c1dca).
usage (repository root): python scripts/make_onehot_z.py"""
import csv, hashlib, os
import numpy as np
root = os.environ.get("ERA_MARKET_ROOT", os.getcwd()); LAB = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
rows = list(csv.DictReader(open(os.path.join(root, "data", "ex", "dataset_A", "manifest.csv"))))
Z = np.zeros((len(rows), 6), dtype=np.float32)
for i, r in enumerate(rows):
    if r["label"] in LAB: Z[i, LAB.index(r["label"])] = 1
os.makedirs(os.path.join(root, "emb"), exist_ok=True); out = os.path.join(root, "emb", "A_eraz_onehot_s0.npy"); np.save(out, Z)
print(out, Z.shape, "sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())
