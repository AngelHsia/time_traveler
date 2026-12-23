"""Turn the fetched Discogs-VI-YT clips into a dataset 'V' in the layout of the other datasets (24 kHz mono wav + manifest.csv)
so that 01_separate.py, 02_embed.py and 02b_embed_muq.py run unchanged with --ds V.
usage: python 167_prep_pairs.py ~/era_market/dvi_pairs   (needs dvi_pairs/pairs_sample.csv, dvi_pairs/audio/*.flac)
writes data/ex/dataset_V/{audio/*.wav, manifest.csv, pairs.csv}.  split = clique-level hash split (80 % train / 20 % validation), identical for both versions of a pair.
manifest columns: sample_id, split, label (own release decade), audio_path, role (orig|cover), clique_id, year, pair_id"""
import csv, hashlib, os, subprocess, sys
import numpy as np, soundfile as sf, torch, torchaudio.functional as AF
from common import ROOT, SR
src = sys.argv[1]; dst = os.path.join(ROOT, "data", "ex", "dataset_V"); os.makedirs(dst + "/audio", exist_ok=True)
pairs = list(csv.DictReader(open(f"{src}/pairs_sample.csv"))); have = {f[:-5] for f in os.listdir(f"{src}/audio") if f.endswith(".flac")}
def split(cid): return "validation" if int(hashlib.md5(cid.encode()).hexdigest(), 16) % 5 == 0 else "train"
def conv(vid):
    out = f"{dst}/audio/{vid}.wav"
    if not os.path.exists(out):
        y, sr = sf.read(f"{src}/audio/{vid}.flac", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        y = AF.resample(torch.from_numpy(y), sr, SR).numpy(); sf.write(out, y, SR, subtype="PCM_16")
    return f"audio/{vid}.wav"
rows, keep = [], []
for i, p in enumerate(pairs):
    o, c = p["orig_version_id"], p["cover_version_id"]
    if o not in have or c not in have: continue
    sp = split(p["clique_id"]); keep.append(p)
    for role, vid, yr in (("orig", o, p["orig_year"]), ("cover", c, p["cover_year"])):
        rows.append(dict(sample_id=vid, split=sp, label=f"{int(yr)//10*10}s", audio_path=conv(vid), role=role, clique_id=p["clique_id"], year=yr, pair_id=p["clique_id"]))
seen = set(); rows = [r for r in rows if not (r["sample_id"] in seen or seen.add(r["sample_id"]))]
with open(f"{dst}/manifest.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(f"{dst}/pairs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(keep[0])); w.writeheader(); w.writerows(keep)
print("pairs", len(keep), "of", len(pairs), "clips", len(rows), "val pairs", sum(r["split"] == "validation" and r["role"] == "orig" for r in rows))
