"""Era read-out of generated accompaniment with a probe trained on INDEPENDENT data (analysis 1 of Angel's list): decade probe (standardised logistic regression, same C and layer as the dataset-A codec probe) trained on codec-resynthesised accompaniment of the Discogs-VI-YT ORIGINALS of dataset V (train split, decades 1960s to 2010s), applied to the stored embeddings of generated accompaniment (`results/<set>_eval_emb.npz`). Writes results/<set>_indep_eval.json in the format of 10_eval_gen.py so that 216_paired_metrics.py reads it unchanged.
usage (server, from ~/era_market): python src/310_independent_probe.py <set> [<set> ...]   (needs emb/V_acccodec_norm.npy and emb/V_muq_acccodec_norm.npy, see queue/1000_codec_V.job)"""
import sys, json, csv, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D = ["1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
M = list(csv.DictReader(open("data/ex/dataset_V/manifest.csv"))); y = np.array([r["label"] for r in M]); tr = np.array([r["split"] == "train" and r["role"] == "orig" and r["label"] in D for r in M]); va = np.array([r["split"] == "validation" and r["role"] == "orig" and r["label"] in D for r in M])
yi = np.array([D.index(v) if v in D else -1 for v in y]); PR = {"mert": ("", 22), "muq": ("muq_", 9)}; models = {}
for k, (pre, L) in PR.items():
    C = json.load(open(f"results/probe_codec_{k}_A.json"))["conds"]["acccodec_norm"]["C"]; E = np.load(f"emb/V_{pre}acccodec_norm.npy", mmap_mode="r")
    X = np.asarray(E[:, L]).astype(np.float32); m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[tr], yi[tr]); models[k] = m
    print(f"{k}: layer {L} C {C} train originals {tr.sum()} val originals {va.sum()} val acc {(m.predict(X[va]) == yi[va]).mean():.3f} (chance 0.167)", flush=True)
for st in sys.argv[1:]:
    J = json.load(open(f"results/{st}_eval.json")); Z = np.load(f"results/{st}_eval_emb.npz"); idx = {n: i for i, n in enumerate(Z["names"])}; rows = []
    for r in J["rows"]:
        i = idx[f"{r['clip']}|{r['cond']}|{r['seed']}"]; q = dict(r)
        for k in PR: p = models[k].predict_proba(Z[k][i:i + 1])[0]; q[f"{k}_probs"] = np.round(p, 4).tolist(); q[f"{k}_exp_decade"] = float((p * np.arange(6)).sum())
        rows.append(q)
    json.dump({"layers": J.get("layers"), "rows": rows, "probe": "dataset V originals, acccodec_norm"}, open(f"results/{st}_indep_eval.json", "w")); print(st, len(rows), "rows", flush=True)
