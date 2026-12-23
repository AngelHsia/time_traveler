#!/usr/bin/env python3
"""Figure 2 and the statistics of Section 3.1: confusion matrices of the V-probes (MERT-v2 layer 22, MuQ layer 9) on the held-out originals of
Discogs-VI-Sub (dataset V). The probes are fitted exactly as in src/310_independent_probe.py (standardised logistic regression on the codec-resynthesised
accompaniment embeddings of the training originals; C read from results/probe_codec_{mert,muq}_A.json). Needs emb/V_acccodec_norm.npy and
emb/V_muq_acccodec_norm.npy (see README, "Discogs-VI-Sub features") and data/ex/dataset_V/manifest.csv.
usage (repository root): python scripts/fig2_probe_confusion.py      -> results/fig2_probe_confusion.{png,json}"""
import csv, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
root = os.environ.get("ERA_MARKET_ROOT", os.getcwd()); os.chdir(root)
D = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
M = list(csv.DictReader(open("data/ex/dataset_V/manifest.csv"))); y = np.array([r["label"] for r in M])
tr = np.array([r["split"] == "train" and r["role"] == "orig" and r["label"] in D for r in M])
va = np.array([r["split"] == "validation" and r["role"] == "orig" and r["label"] in D for r in M])
yi = np.array([D.index(v) if v in D else -1 for v in y]); PR = {"mert": ("", 22, "MERT-v2, layer 22"), "muq": ("muq_", 9, "MuQ, layer 9")}
out = {}; fig, ax = plt.subplots(1, 2, figsize=(11, 5))
for a, (k, (pre, L, title)) in zip(ax, PR.items()):
    C = json.load(open(f"results/probe_codec_{k}_A.json"))["conds"]["acccodec_norm"]["C"]; E = np.load(f"emb/V_{pre}acccodec_norm.npy", mmap_mode="r")
    X = np.asarray(E[:, L]).astype(np.float32); m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], yi[tr])
    p = m.predict(X[va]); t = yi[va]; cm = np.zeros((6, 6), int)
    for ti, pi in zip(t, p): cm[ti, pi] += 1
    rec = cm.diagonal() / cm.sum(1)
    out[k] = dict(layer=L, C=C, n_val=int(va.sum()), n_train=int(tr.sum()), accuracy=float((p == t).mean()), within_one_decade=float((abs(p - t) <= 1).mean()),
                  mae_decades=float(abs(p - t).mean()), recall_per_decade=dict(zip(D, np.round(rec, 3).tolist())), confusion_counts=cm.tolist())
    print(f"{title}: n_val {va.sum()} acc {out[k]['accuracy']:.3f} within +-1 {out[k]['within_one_decade']:.3f} MAE {out[k]['mae_decades']:.2f} recall {np.round(rec * 100).astype(int).tolist()}")
    a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6): a.text(j, i, f"{100 * cm[i, j] / cm[i].sum():.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=7, color="white" if cm[i, j] / cm[i].sum() > .5 else "black")
    a.set_xticks(range(6), D, rotation=45); a.set_yticks(range(6), D); a.set_xlabel("predicted decade"); a.set_ylabel("true decade"); a.set_title(f"{title} (acc {100 * out[k]['accuracy']:.1f}%)")
fig.tight_layout(); fig.savefig("results/fig2_probe_confusion.png", dpi=180); json.dump(out, open("results/fig2_probe_confusion.json", "w"), indent=1)
