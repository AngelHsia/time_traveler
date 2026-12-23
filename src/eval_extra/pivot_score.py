"""CLEWS (same model, embedding and distance as clews_content.py) and chroma-DTW (functions of src/311_content_refs.py) retrieval of the source song for generation directories.
Gallery: the 24 songs listed in the directory's picked.txt (original accompaniment stems; original mixes). Writes results/eval_extra/pivot_content/<dir>.json (rows per file and summary).
usage (from ~/era_market): PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py <dir> [<dir> ...]"""
import csv, glob, json, os, re, sys
import numpy as np, torch, soundfile as sf, librosa
from omegaconf import OmegaConf
from scipy.signal import butter, sosfilt
from common import ROOT, SR, manifest
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "clews_content.py")).read()
head = src[src.index("conf = OmegaConf.load"):src.index('pick = [l.split(",")')].replace("a.ckpt", "CKPT").replace("os.makedirs(a.out, exist_ok=True)", "")
ns = dict(globals()); ns["CKPT"] = f"{ROOT}/ext/clews/dvi-clews/checkpoint_best.ckpt"; exec(head, ns)
emb, wav, gallery, score = ns["emb"], ns["wav"], ns["gallery"], ns["score"]
c3 = open(f"{ROOT}/src/311_content_refs.py").read()
n3 = {"np": np, "librosa": librosa, "sosfilt": sosfilt, "HP": butter(4, 261, btype="high", fs=SR, output="sos"), "SR": SR}
exec(c3[c3.index("def chroma("):c3.index("res = []")], n3)
rows = {r["sample_id"]: r for r in manifest("A")}
DEC = [f"{y}s" for y in range(1960, 2020, 10)]
cache = {}
def refs(ids):
    k = tuple(ids)
    if k not in cache:
        ds = "V" if ids[0].startswith("V") else "A"
        acc = [np.load(f"{ROOT}/stems/{ds}/{s}.npz")["accomp"].astype(np.float32) for s in ids]
        mix = [wav(rows[s]["path"] if ds == "A" else f"{ROOT}/data/ex/dataset_V/audio/{s}.wav") for s in ids]
        O = {}
        for s, y in zip(ids, acc): C = n3["chroma"](y); O[s] = {"C": C, "ch": n3["chords"](C)}
        cache[k] = (gallery(acc), gallery(mix), O)
    return cache[k]
os.makedirs(f"{ROOT}/results/eval_extra/pivot_content", exist_ok=True)
for d in sys.argv[1:]:
    pick = [l.split(",") for l in open(f"{ROOT}/{d}/picked.txt").read().split("\n") if l]; ids = [p[0] for p in pick]; source = dict(pick)
    G_acc, G_mix, O = refs(ids); R = []
    for i, s in enumerate(ids):
        for f in sorted(glob.glob(f"{ROOT}/{d}/{s}_*_acc.wav")):
            cond, seed = re.match(rf"{re.escape(s)}_(.+)_s(\d+)_acc\.wav$", os.path.basename(f)).groups()
            y = wav(f); z = emb(y); C = n3["chroma"](y); cr = n3["score"](C, n3["chords"](C), ids, O, s)
            R.append({"clip": s, "cond": cond, "seed": int(seed), "group": "neutral" if cond == "neutral" else "source" if cond == source[s] else "non_source",
                      "clews": score(z, G_acc, i), "clews_mix_gallery": score(z, G_mix, i), "clews_remix": score(emb(wav(f[:-8] + "_remix.wav")), G_mix, i), "chroma_top1": cr["top1"], "chord_agree": cr["chord_agree"]})
    S = {}
    for g in ("non_source", "neutral", "source"):
        Q = [r for r in R if r["group"] == g]
        if not Q: continue
        clip = lambda fn: np.array([np.mean([fn(r) for r in Q if r["clip"] == s]) for s in ids if any(r["clip"] == s for r in Q)])
        w = np.array([sum(r["clip"] == s for r in Q) for s in ids if any(r["clip"] == s for r in Q)])
        ix = np.random.default_rng(0).integers(0, len(w), (50000, len(w)))
        def stat(fn):
            v = clip(fn); return [float((v * w).sum() / w.sum()), [float(x) for x in np.percentile((v * w)[ix].sum(1) / w[ix].sum(1), [2.5, 97.5])]]
        S[g] = {"files": len(Q), "clews_top1": stat(lambda r: r["clews"]["top1"]), "clews_dist": stat(lambda r: r["clews"]["dist"]), "clews_mix_gallery_top1": stat(lambda r: r["clews_mix_gallery"]["top1"]),
                "clews_remix_top1": stat(lambda r: r["clews_remix"]["top1"]), "chroma_top1": stat(lambda r: r["chroma_top1"]), "chord_agree": stat(lambda r: r["chord_agree"])}
    json.dump({"dir": d, "summary": S, "rows": R}, open(f"{ROOT}/results/eval_extra/pivot_content/{d}.json", "w"))
    for g, v in S.items():
        print(f"{d:34s} {g:10s} n {v['files']:4d} CLEWS {v['clews_top1'][0]:.3f} dist {v['clews_dist'][0]:.2f} mixgal {v['clews_mix_gallery_top1'][0]:.3f} remix {v['clews_remix_top1'][0]:.3f} chroma {v['chroma_top1'][0]:.3f} chord {v['chord_agree'][0]:.3f}", flush=True)
