"""CLEWS nearest neighbour of each of the 24 development mixes among (a) the dataset-A TRAIN mixes (generator training) and (b) the dataset-V TRAIN originals (V-probe training).
Reference distances from results/eval_extra/clews_content.txt: codec round trip of a stem against the mix about 1.1, real covers about 2.0, unrelated songs about 4.2.
usage (from ~/era_market): PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_leakage.py"""
import csv, json, os, sys, numpy as np, torch, soundfile as sf
src = open(os.path.join(os.path.dirname(__file__), "clews_content.py")).read()
# model loading and embedding helpers of clews_content.py, unchanged
head = src[src.index("conf = OmegaConf.load"):src.index('pick = [l.split(",")')]
head = head.replace("a.ckpt", "CKPT").replace("os.makedirs(a.out, exist_ok=True)", "")
import librosa
from omegaconf import OmegaConf
from common import ROOT, SR, manifest
ns = dict(globals()); ns["CKPT"] = f"{ROOT}/ext/clews/dvi-clews/checkpoint_best.ckpt"; exec(head, ns)
emb, wav, net = ns["emb"], ns["wav"], ns["net"]
rows = {r["sample_id"]: r for r in manifest("A")}
ids = [l.split(",")[0] for l in open(f"{ROOT}/gen/picked.txt").read().split("\n") if l]
Q = [emb(wav(rows[s]["path"])) for s in ids]
def nearest(paths, names):
    Z = torch.cat([emb(sf.read(p, dtype="float32")[0]) for p in paths])
    with torch.inference_mode():
        D = np.stack([net.distances(q, Z)[0].cpu().numpy() for q in Q])
    return {s: {"min": float(D[i].min()), "nearest": names[int(D[i].argmin())], "median": float(np.median(D[i]))} for i, s in enumerate(ids)}
a = [r for r in manifest("A") if r["split"] == "train" and r["label"]]
M = list(csv.DictReader(open(f"{ROOT}/data/ex/dataset_V/manifest.csv")))
v = [r for r in M if r["split"] == "train" and r["role"] == "orig"]
out = {"A_train": nearest([r["path"] for r in a], [r["sample_id"] for r in a]),
       "V_train_originals": nearest([f"{ROOT}/data/ex/dataset_V/{r['audio_path']}" for r in v], [r["sample_id"] for r in v])}
out["n"] = {"A_train": len(a), "V_train_originals": len(v)}
json.dump(out, open(f"{ROOT}/results/eval_extra/pivot_leakage.json", "w"), indent=1)
for k in ("A_train", "V_train_originals"):
    m = np.array([x["min"] for x in out[k].values()]); print(k, out["n"][k], "min distance: min %.2f median %.2f; below 0.3: %d, below 1.5: %d, below 2.3: %d" % (m.min(), np.median(m), (m < 0.3).sum(), (m < 1.5).sum(), (m < 2.3).sum()))
