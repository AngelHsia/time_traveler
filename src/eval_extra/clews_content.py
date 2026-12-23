"""CLEWS content preservation of stored generations (no generation). Checkpoint: Discogs-VI CLEWS ('dvi-clews', Zenodo 15045900).
Embedding: mono 16 kHz, the model's shingles at 5 s hop. Distance: the model's own track distance (net.distances, redux from its configuration; lower = closer).
Also reported: cosine between L2-normalised mean shingle embeddings (protocol of src/202_clews_identity.py).
Gallery of 24 songs (chance top-1 1/24): generated accompaniment `*_acc.wav` against the 24 original accompaniment stems (same gallery as the chroma-DTW protocol, src/311_content_refs.py)
and against the 24 original mixes; vocal remix `*_remix.wav` against the 24 original mixes.
Real-cover anchor: dataset-V validation pairs in groups of 24 (grouping of src/311_content_refs.py), cover against the originals of its group.
usage (from ~/era_market): PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/clews_content.py --extra_root eval_extra_tmp"""
import argparse, csv, glob, json, os, re, sys
import numpy as np, torch, librosa, soundfile as sf
from omegaconf import OmegaConf
from common import ROOT, SR, manifest

SYSTEMS = {  # name: directory
    "ours_dose5_s0": "ace_era_gen_on_lora_aug_e24_dose5p0_s0", "ours_dose5_s1": "ace_era_gen_on_lora_aug_e24_dose5p0_s1",
    "static_control": "ace_era_gen_on_lora_aug_e24_static_s0",
    "ours_dose1": "ace_era_gen_demo_d1.0_s0", "ours_dose2": "ace_era_gen_demo_d2.0_s0", "ours_dose3": "ace_era_gen_demo_d3.0_s0", "ours_dose4": "ace_era_gen_demo_d4.0_s0",
    "musicgen_melody_prompt": "gen", "musecontrollite": "mcl_gen", "musicgen_era_adapter": "gen_demo_old_adapter", "musicgen_era_control": "gen_demo_old_control",
    "stemfx_gen": "stemfx_gen", "stemfx_nn": "stemfx_nn", "stemfx_contrast": "stemfx_contrast", "stemfx_c05": "stemfx_c05", "stemfx_c1": "stemfx_c1", "stemfx_c4": "stemfx_c4"}
DECADES = [f"{y}s" for y in range(1960, 2020, 10)]
ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default=os.path.join(ROOT, "ext/clews/dvi-clews/checkpoint_best.ckpt"))
ap.add_argument("--extra_root", default=None, help="second place to look for a system directory (audio restored from backup)")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "eval_extra"))
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

conf = OmegaConf.load(os.path.join(os.path.dirname(a.ckpt), "configuration.yaml"))
from models.clews import Model
net = Model(conf.model, sr=conf.data.samplerate)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
sd = ck["model"] if "model" in ck else ck
sd = {k.replace("_forward_module.", "").removeprefix("module."): v for k, v in sd.items()}
msg = net.load_state_dict(sd, strict=False); print("load:", msg)
assert not msg.missing_keys and not msg.unexpected_keys
net = net.cuda().eval(); CSR = conf.data.samplerate

def emb(y):
    y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=SR, target_sr=CSR)
    with torch.inference_mode():
        return net(torch.from_numpy(y)[None].cuda(), shingle_hop=5.0).float()  # (1,S,C)

def wav(p):
    y, sr = sf.read(p, dtype="float32"); assert sr == SR and y.ndim == 1, (p, sr, y.shape)
    return y

def gallery(audios):
    Z = [emb(y) for y in audios]
    return torch.cat(Z), torch.nn.functional.normalize(torch.cat([z.mean(1) for z in Z]), dim=1)

def score(z, G, own):
    with torch.inference_mode():
        d = net.distances(z, G[0])[0].cpu().numpy()
        c = (torch.nn.functional.normalize(z.mean(1), dim=1) @ G[1].T)[0].cpu().numpy()
    others = np.arange(len(d)) != own
    rank = int((d < d[own]).sum()) + 1; crank = int((c > c[own]).sum()) + 1
    return {"dist": float(d[own]), "dist_other": float(d[others].mean()), "top1": int(rank == 1), "rr": 1 / rank,
            "cos": float(c[own]), "cos_top1": int(crank == 1)}

pick = [l.split(",") for l in open(os.path.join(ROOT, "gen", "picked.txt")).read().split("\n") if l]
ids = [p[0] for p in pick]; source = dict(pick); assert len(ids) == 24
rows = {r["sample_id"]: r for r in manifest("A")}
stems = {s: np.load(os.path.join(ROOT, "stems", "A", s + ".npz")) for s in ids}
voc = {s: stems[s]["vocals"].astype(np.float32) for s in ids}
G_acc = gallery([stems[s]["accomp"].astype(np.float32) for s in ids])
G_mix = gallery([wav(rows[s]["path"]) for s in ids])
R = []  # per scored file

def add(system, kind, gal, clip, cond, seed, z, G, own):
    R.append({"system": system, "kind": kind, "gallery": gal, "clip": clip, "cond": cond, "seed": seed, **score(z, G, own)})

# anchors on the 24 songs
for i, s in enumerate(ids):
    codec = np.load(os.path.join(ROOT, "stems_codec", "A", s + ".npz"))["accomp"].astype(np.float32)
    z = emb(codec); add("anchor_codec_roundtrip", "acc", "acc", s, "anchor", 0, z, G_acc, i); add("anchor_codec_roundtrip", "acc", "mix", s, "anchor", 0, z, G_mix, i)
    add("anchor_codec_roundtrip", "remix", "mix", s, "anchor", 0, emb(np.clip(voc[s] + codec, -1, 1)), G_mix, i)
    add("anchor_original_stems_sum", "remix", "mix", s, "anchor", 0, emb(np.clip(voc[s] + stems[s]["accomp"].astype(np.float32), -1, 1)), G_mix, i)

# real covers (dataset V validation)
P = {}
for r in csv.DictReader(open(os.path.join(ROOT, "data/ex/dataset_V/manifest.csv"))):
    if r["split"] == "validation": P.setdefault(r["pair_id"], {})[r["role"]] = r["sample_id"]
pairs = sorted(k for k, v in P.items() if "orig" in v and "cover" in v); np.random.default_rng(0).shuffle(pairs)
vmix = lambda i: wav(os.path.join(ROOT, "data/ex/dataset_V/audio", i + ".wav"))
vacc = lambda i: np.load(os.path.join(ROOT, "stems", "V", i + ".npz"))["accomp"].astype(np.float32)
for g in range(0, len(pairs) - 23, 24):
    grp = pairs[g:g + 24]
    Ga = gallery([vacc(P[p]["orig"]) for p in grp]); Gm = gallery([vmix(P[p]["orig"]) for p in grp])
    for i, p in enumerate(grp):
        add("anchor_real_cover_V", "acc", "acc", p, "anchor", g // 24, emb(vacc(P[p]["cover"])), Ga, i)
        add("anchor_real_cover_V", "remix", "mix", p, "anchor", g // 24, emb(vmix(P[p]["cover"])), Gm, i)
print("anchors done", len(R), flush=True)

inventory = {}
pat = re.compile(r"^(A_[0-9a-f]+)_(neutral|\d{4}s)_s(\d+)_(acc|remix)\.wav$")
for name, d in SYSTEMS.items():
    path = os.path.join(ROOT, d)
    if not glob.glob(os.path.join(path, "*.wav")) and a.extra_root: path = os.path.join(ROOT, a.extra_root, d)
    files = [(f, pat.match(os.path.basename(f))) for f in sorted(glob.glob(os.path.join(path, "*.wav")))]
    files = [(f, m) for f, m in files if m and m.group(1) in source]
    inventory[name] = {"dir": os.path.relpath(path, ROOT), "wavs": len(files), "conditions": sorted({m.group(2) for _, m in files}), "seeds": sorted({int(m.group(3)) for _, m in files})}
    print(name, inventory[name], flush=True)
    for f, m in files:
        s, cond, seed, kind = m.group(1), m.group(2), int(m.group(3)), m.group(4)
        z = emb(wav(f)); i = ids.index(s)
        if kind == "acc": add(name, "acc", "acc", s, cond, seed, z, G_acc, i)
        add(name, kind, "mix", s, cond, seed, z, G_mix, i)

# summary: average seeds inside each clip x condition cell, then cells; 95% interval by resampling songs (50,000 draws, seed 0)
M = ("dist", "dist_other", "top1", "rr", "cos", "cos_top1")
def summarise(sel):
    cells = {}
    for r in sel: cells.setdefault((r["clip"], r["seed"] if r["system"] == "anchor_real_cover_V" else 0, r["cond"]), []).append(r)
    C = {k: {m: np.mean([x[m] for x in v]) for m in M} for k, v in cells.items()}
    by = {}
    for (clip, grp, _), v in C.items(): by.setdefault((clip, grp), []).append(v)
    keys = sorted(by); n = np.array([len(by[k]) for k in keys])
    out = {"cells": len(C), "songs": len(keys), "files": len(sel)}
    ix = np.random.default_rng(0).integers(0, len(keys), (50000, len(keys)))
    for m in M:
        tot = np.array([sum(v[m] for v in by[k]) for k in keys])
        out[m] = float(tot.sum() / n.sum())
        if m in ("dist", "top1"): out[m + "_ci95"] = [float(x) for x in np.percentile(tot[ix].sum(1) / n[ix].sum(1), [2.5, 97.5])]
    return out

S = {}
pooled = [{**r, "system": "ours_dose5_s0s1"} for r in R if r["system"] in ("ours_dose5_s0", "ours_dose5_s1")]
allr = R + pooled
for key in sorted({(r["system"], r["kind"], r["gallery"]) for r in allr}):
    sel = [r for r in allr if (r["system"], r["kind"], r["gallery"]) == key]
    name = "|".join(key)
    if key[0].startswith("anchor"): S[name] = {"anchor": summarise(sel)}; continue
    S[name] = {"non_source": summarise([r for r in sel if r["cond"] != "neutral" and r["cond"] != source[r["clip"]]]),
               "neutral": summarise([r for r in sel if r["cond"] == "neutral"]),
               "source": summarise([r for r in sel if r["cond"] == source[r["clip"]]])}

json.dump({"ckpt": os.path.relpath(a.ckpt, ROOT), "chance_top1": 1 / 24, "v_galleries": len(pairs) // 24, "inventory": inventory, "summary": S},
          open(os.path.join(a.out, "clews_content.json"), "w"), indent=1)
json.dump(R, open(os.path.join(a.out, "clews_content_rows.json"), "w"))
lines = [f"{'system|output|gallery':44}{'group':>11}{'cells':>7}{'dist':>8}{'other':>8}{'top1':>7}{'  top1 95% CI':>16}{'mrr':>7}{'cos':>7}{'costop1':>8}"]
for name, groups in S.items():
    for g, v in groups.items():
        lines.append(f"{name:44}{g:>11}{v['cells']:>7}{v['dist']:>8.4f}{v['dist_other']:>8.4f}{v['top1']:>7.3f}  [{v['top1_ci95'][0]:.3f}, {v['top1_ci95'][1]:.3f}]{v['rr']:>7.3f}{v['cos']:>7.3f}{v['cos_top1']:>8.3f}")
open(os.path.join(a.out, "clews_content.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
