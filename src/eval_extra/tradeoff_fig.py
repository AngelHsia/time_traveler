"""Content preservation against era shift, one point per system (A24, stored read-outs only).
x: CLEWS accompaniment top-1 among 24, non-source requests (results/eval_extra/clews_content.json).
y: era gap on non-source requests = change from neutral in P(target) minus change in P(source), seeds averaged per clip,
read by the dataset-V probe (training code of src/310_independent_probe.py) on stored embeddings results/<set>_eval_emb.npz. 95% intervals resample the 24 clips (50,000 draws, seed 0).
usage (from ~/era_market): venv/bin/python src/eval_extra/tradeoff_fig.py -> results/eval_extra/tradeoff_clews.{json,txt,png}"""
import csv, json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

D = [f"{y}s" for y in range(1960, 2020, 10)]
M = list(csv.DictReader(open("data/ex/dataset_V/manifest.csv")))
tr = np.array([r["split"] == "train" and r["role"] == "orig" and r["label"] in D for r in M])
yi = np.array([D.index(r["label"]) if r["label"] in D else -1 for r in M])
probes = {}
for k, (pre, L) in {"mert": ("", 22), "muq": ("muq_", 9)}.items():
    C = json.load(open(f"results/probe_codec_{k}_A.json"))["conds"]["acccodec_norm"]["C"]
    X = np.asarray(np.load(f"emb/V_{pre}acccodec_norm.npy", mmap_mode="r")[:, L]).astype(np.float32)
    probes[k] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], yi[tr])

# CLEWS name: (label, [evaluation sets])
S = {"ours_dose5_s0s1": ("Era adapter, dose 5", ["ace_era_gen_on_lora_aug_e24_dose5p0_s0", "ace_era_gen_on_lora_aug_e24_dose5p0_s1"]),
     "static_control": ("Static control", ["ace_era_gen_on_lora_aug_e24_static_s0"]),
     **{f"ours_dose{d}": (f"Era adapter, dose {d}", [f"ace_era_gen_demo_d{d}.0_s0"]) for d in (1, 2, 3, 4)},
     "musicgen_melody_prompt": ("MusicGen-Melody prompts", ["gen"]), "musecontrollite": ("MuseControlLite", ["mcl"]),
     "musicgen_era_adapter": ("MusicGen era adapter", ["gen_demo_old_adapter"]), "musicgen_era_control": ("MusicGen adapter, LEACE z", ["gen_demo_old_control"]),
     "stemfx_gen": ("StemFX", ["stemfx_gen"]), "stemfx_contrast": ("StemFX contrast", ["stemfx_contrast"])}
CL = json.load(open("results/eval_extra/clews_content.json"))["summary"]

def clip_gaps(name, enc):
    J = json.load(open(f"results/{name}_eval.json"))["rows"]; Z = np.load(f"results/{name}_eval_emb.npz"); idx = {n: i for i, n in enumerate(Z["names"])}
    X = np.stack([Z[enc][idx[f"{r['clip']}|{r['cond']}|{r['seed']}"]] for r in J]); P = probes[enc].predict_proba(X)
    cell, src = {}, {}
    for r, p in zip(J, P): cell.setdefault((r["clip"], r["cond"]), []).append(p); src[r["clip"]] = r["true"]
    out = {}
    for c, s in src.items():
        base = np.mean(cell[c, "neutral"], 0); g = []
        for t in D:
            if t != s and (c, t) in cell:
                d = np.mean(cell[c, t], 0) - base; g.append(d[D.index(t)] - d[D.index(s)])
        out[c] = (float(np.mean(g)), len(g))
    return out

res, skipped = {}, {}
for key, (label, sets) in S.items():
    try:
        v = {"label": label, "sets": sets, "clews_top1": CL[f"{key}|acc|acc"]["non_source"]["top1"], "clews_ci": CL[f"{key}|acc|acc"]["non_source"]["top1_ci95"]}
        for enc in probes:
            runs = [clip_gaps(n, enc) for n in sets]; clips = sorted(runs[0])
            val = np.array([np.mean([r[c][0] for r in runs]) for c in clips]); w = np.array([runs[0][c][1] for c in clips])
            ix = np.random.default_rng(0).integers(0, len(clips), (50000, len(clips)))
            v[enc] = float((val * w).sum() / w.sum()); v[enc + "_ci"] = [float(x) for x in np.percentile((val * w)[ix].sum(1) / w[ix].sum(1), [2.5, 97.5])]
            v["cells"] = int(w.sum())
        res[key] = v
    except FileNotFoundError as e:
        skipped[key] = str(e.filename)
json.dump({"systems": res, "skipped": skipped}, open("results/eval_extra/tradeoff_clews.json", "w"), indent=1)
lines = [f"{'system':26}{'cells':>6}{'CLEWS top1':>12}{'MERT gap [95% CI]':>28}{'MuQ gap [95% CI]':>28}"]
for v in res.values():
    f = lambda k: f"{v[k]:+.3f} [{v[k+'_ci'][0]:+.3f}, {v[k+'_ci'][1]:+.3f}]"
    lines.append(f"{v['label']:26}{v['cells']:>6}{v['clews_top1']:>12.3f}{f('mert'):>28}{f('muq'):>28}")
lines += [f"skipped (no stored file): {k} {p}" for k, p in skipped.items()]
open("results/eval_extra/tradeoff_clews.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

# numbered markers with a key: many points overlap at the chance level
fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
fig.subplots_adjust(left=.07, right=.98, top=.9, bottom=.34, wspace=.08)
for ax, enc, title in zip(axes, ("mert", "muq"), ("MERT probe", "MuQ probe")):
    ax.axvline(1 / 24, color="#9aa5ad", lw=1, ls=":"); ax.axhline(0, color="#9aa5ad", lw=1)
    for n, (key, v) in enumerate(res.items(), 1):
        col = "#b75222" if key.startswith("ours") else "#166085"
        x, y = v["clews_top1"], v[enc]
        ax.errorbar(x, y, yerr=[[y - v[enc + "_ci"][0]], [v[enc + "_ci"][1] - y]], fmt="none", ecolor=col, alpha=.35)
        ax.scatter(x, y, s=170, color=col, zorder=3); ax.text(x, y, str(n), color="white", fontsize=8, weight="bold", ha="center", va="center", zorder=4)
    ax.set_title(title, weight="bold"); ax.set_xlim(-.05, 1.05); ax.grid(color="#e2e8ec"); ax.set_xlabel("CLEWS accompaniment top-1 (dotted: chance)")
axes[0].set_ylabel("Era gap, non-source requests")
for n, (key, v) in enumerate(res.items(), 1):
    col = "#b75222" if key.startswith("ours") else "#166085"
    fig.text(.07 + .31 * ((n - 1) % 3), .2 - .04 * ((n - 1) // 3), f"{n}  {v['label']}", color=col, fontsize=9)
fig.text(.07, .02, "24 development clips; probes trained on dataset-V originals; MusicGen-Melody prompts and MuseControlLite cover three decades.", fontsize=8)
fig.savefig("results/eval_extra/tradeoff_clews.png", dpi=180)
