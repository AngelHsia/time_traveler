#!/usr/bin/env python3
"""Write gen/picked.txt, the A24 evaluation list: the first N/6 validation clips of every decade in manifest order, one "sample_id,label" per line
(same selection as src/07_generate.py with --n 24, without loading any model). Other scripts read <set>/picked.txt of the output directory;
src/eval_extra/*.py read gen/picked.txt.
usage (repository root): python scripts/make_a24_list.py [--n 24] [--out gen]"""
import argparse, csv, os
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=24); ap.add_argument("--out", default="gen"); a = ap.parse_args()
root = os.environ.get("ERA_MARKET_ROOT", os.getcwd()); LAB = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
rows = [r for r in csv.DictReader(open(os.path.join(root, "data", "ex", "dataset_A", "manifest.csv"))) if r["split"] == "validation"]
per = a.n // 6; pick = []
for lab in LAB: pick += [r for r in rows if r["label"] == lab][:per]
os.makedirs(os.path.join(root, a.out), exist_ok=True)
with open(os.path.join(root, a.out, "picked.txt"), "w") as f: f.write("\n".join(r["sample_id"] + "," + r["label"] for r in pick))
print(len(pick), "clips ->", os.path.join(root, a.out, "picked.txt"))
