#!/usr/bin/env python3
"""Rebuild data/ex/dataset_<ds>/ (audio/*.wav + manifest.csv) in the layout that src/common.py expects, from the shared data pack
(manifest_<ds>.csv + audio/audio_<ds>.tar). The pack is not part of this repository (the audio is licensed data, see README).

usage (from the repository root, ERA_MARKET_ROOT defaults to the current directory):
  python scripts/prepare_data_from_pack.py --pack /path/to/data_pack --ds A
  python scripts/prepare_data_from_pack.py --pack /path/to/data_pack --ds V
  python scripts/prepare_data_from_pack.py --pack /path/to/data_pack --ds A --root /tmp/smoke_root --subset 8 2     # small test copy

--subset TRAIN VAL   keep only the first TRAIN training and VAL validation clips of every decade (manifest order; unlabelled clips dropped)
--orig-only          dataset V only: keep originals (the V-probe is trained and evaluated on originals only)
The rows keep the order of the pack manifest (the order matters: emb/A_eraz_onehot_s0.npy and the A24 list are defined on it).
A column sha256 (of the wav file) is added for dataset A; src/315_heldout_v24.py reads it for its leakage check."""
import argparse, csv, hashlib, os, tarfile, sys
import soundfile as sf
ap = argparse.ArgumentParser()
ap.add_argument("--pack", required=True); ap.add_argument("--ds", required=True, choices=["A", "V"])
ap.add_argument("--root", default=os.environ.get("ERA_MARKET_ROOT", os.getcwd()))
ap.add_argument("--subset", type=int, nargs=2, metavar=("TRAIN", "VAL")); ap.add_argument("--orig-only", action="store_true")
a = ap.parse_args()
LAB = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
rows = list(csv.DictReader(open(os.path.join(a.pack, f"manifest_{a.ds}.csv"))))
if a.orig_only: rows = [r for r in rows if r.get("role") == "orig"]
if a.subset:
    keep, cnt = [], {}
    for r in rows:
        if r["label"] not in LAB or r["split"] not in ("train", "validation"): continue
        k = (r["label"], r["split"]); cnt[k] = cnt.get(k, 0) + 1
        if cnt[k] <= a.subset[0 if r["split"] == "train" else 1]: keep.append(r)
    rows = keep
dst = os.path.join(a.root, "data", "ex", f"dataset_{a.ds}"); os.makedirs(os.path.join(dst, "audio"), exist_ok=True)
tar = os.path.join(a.pack, "audio", f"audio_{a.ds}.tar"); want = {f"audio/{r['sample_id']}.wav" for r in rows}; n = 0
with tarfile.open(tar) as t:
    for m in t:
        if m.name in want and not os.path.exists(os.path.join(dst, m.name)):
            m.name = m.name; t.extract(m, dst, filter="data"); n += 1
for r in rows:
    r["audio_path"] = f"audio/{r['sample_id']}.wav"; fp = os.path.join(dst, r["audio_path"])
    if not os.path.exists(fp): sys.exit(f"missing audio for {r['sample_id']} in {tar}")
    if a.ds == "A": r["sha256"] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
info = sf.info(os.path.join(dst, rows[0]["audio_path"])); assert info.samplerate == 24000 and info.channels == 1, info
with open(os.path.join(dst, "manifest.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"dataset {a.ds}: {len(rows)} rows, {n} files extracted -> {dst}")
