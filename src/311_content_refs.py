"""Content metrics against reference values (analyses 2 and 3 of Angel's list), CPU. Same chroma / chord / DTW definitions as 13_content_metrics.py.
mode acc : song identity of GENERATED ACCOMPANIMENT alone: each generated `<song>_<era>_s<seed>_acc.wav` is compared with the ORIGINAL accompaniment stems of all picked songs (top-1 among N, reciprocal rank, own similarity, mean similarity to the other songs = floor, chord agreement with its rotation floor); reference rows `codec_roundtrip` (original accompaniment through the codec, stems_codec) and the same metrics for every condition.
mode pairs: the same metrics on real original/cover pairs of dataset V (validation, groups of 24 pairs; cover mix vs the originals of the group), i.e. what a real cover scores.
usage (server, from ~/era_market): GENDIR=<set> python src/311_content_refs.py acc --out results/content_acc_<set>.json ; python src/311_content_refs.py pairs --out results/content_pairs_V.json"""
import sys, os, json, csv, numpy as np, soundfile as sf, librosa
from scipy.signal import butter, sosfilt
from common import ROOT, SR
mode = sys.argv[1]; out = sys.argv[sys.argv.index("--out") + 1]; HP = butter(4, 261, btype="high", fs=SR, output="sos")
def chroma(y): return librosa.feature.chroma_cqt(y=sosfilt(HP, y).astype(np.float32), sr=SR, hop_length=1024)
def dtw(A, B): D, wp = librosa.sequence.dtw(X=A, Y=B, metric="cosine"); return float(1 - D[-1, -1] / len(wp)), wp[::-1]
T = np.zeros((24, 12))
for k in range(12): T[k, [k, (k + 4) % 12, (k + 7) % 12]] = 1; T[12 + k, [k, (k + 3) % 12, (k + 7) % 12]] = 1
def chords(C): return (T @ (C / (np.linalg.norm(C, axis=0, keepdims=True) + 1e-9))).argmax(0)
def rot(l, s): return np.where(l < 12, (l + s) % 12, 12 + (l - 12 + s) % 12)
def score(Cq, cq, ids, O, s):
    sims = {t: dtw(O[t]["C"], Cq)[0] for t in ids}; rank = sorted(ids, key=lambda t: -sims[t]).index(s) + 1; _, wp = dtw(O[s]["C"], Cq)
    return {"rank": rank, "top1": int(rank == 1), "rr": 1 / rank, "sim_own": sims[s], "sim_other": float(np.mean([sims[t] for t in ids if t != s])), "chord_agree": float(np.mean(O[s]["ch"][wp[:, 0]] == cq[wp[:, 1]])), "chord_floor": float(np.mean([np.mean(O[s]["ch"][wp[:, 0]] == rot(cq, k)[wp[:, 1]]) for k in range(1, 12)]))}
res = []
if mode == "acc":
    G = os.path.join(ROOT, os.environ["GENDIR"]); ids = [l.split(",")[0] for l in open(os.path.join(G, "picked.txt")).read().split("\n") if l]
    O = {}
    for s in ids: y = np.load(os.path.join(ROOT, "stems", "A", s + ".npz"))["accomp"].astype(np.float32); C = chroma(y); O[s] = {"C": C, "ch": chords(C)}
    for s in ids:
        y = np.load(os.path.join(ROOT, "stems_codec", "A", s + ".npz"))["accomp"].astype(np.float32); C = chroma(y); res.append({"clip": s, "cond": "codec_roundtrip", "seed": 0, **score(C, chords(C), ids, O, s)})
        for e in os.environ.get("ERAS", "neutral,1960s,1970s,1980s,1990s,2000s,2010s").split(","):
            for sd in (0, 1):
                C = chroma(sf.read(os.path.join(G, f"{s}_{e}_s{sd}_acc.wav"), dtype="float32")[0]); res.append({"clip": s, "cond": e, "seed": sd, **score(C, chords(C), ids, O, s)})
else:
    M = list(csv.DictReader(open(os.path.join(ROOT, "data/ex/dataset_V/manifest.csv")))); P = {}
    for r in M:
        if r["split"] == "validation": P.setdefault(r["pair_id"], {})[r["role"]] = r["sample_id"]
    pairs = sorted(k for k, v in P.items() if "orig" in v and "cover" in v); rng = np.random.default_rng(0); rng.shuffle(pairs)
    rd = lambda i: sf.read(os.path.join(ROOT, "data/ex/dataset_V/audio", i + ".wav"), dtype="float32")[0]
    for g in range(0, len(pairs) - 23, 24):
        grp = pairs[g:g + 24]; O = {}
        for p in grp: C = chroma(rd(P[p]["orig"])); O[p] = {"C": C, "ch": chords(C)}
        for p in grp: C = chroma(rd(P[p]["cover"])); res.append({"clip": p, "cond": "real_cover", "seed": g // 24, **score(C, chords(C), grp, O, p)})
json.dump(res, open(out, "w"))
for c in sorted({r["cond"] for r in res}):
    R = [r for r in res if r["cond"] == c]; m = lambda k: np.mean([r[k] for r in R])
    print(f"{c:16s} n {len(R):4d} top1 {m('top1'):.3f} mrr {m('rr'):.3f} sim_own {m('sim_own'):.3f} sim_other {m('sim_other'):.3f} chord {m('chord_agree'):.3f} floor {m('chord_floor'):.3f}")
