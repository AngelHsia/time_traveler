"""Era and content table of the pivot runs. Era: gap (gain of P(target) plus drop of P(source) against neutral, non-source requests, runs averaged per clip, 24-clip bootstrap) and target-decade top-1,
with probes trained on dataset-V originals (as src/eval_extra/tradeoff_fig.py, on stored embeddings) and on dataset A (probabilities of 10_eval_gen.py). Content: results/eval_extra/pivot_content/<dir>.json.
usage (from ~/era_market): venv/bin/python src/eval_extra/pivot_table.py -> results/eval_extra/pivot_table.{json,txt}"""
import csv, json, os, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tradeoff_fig.py")).read()
exec(src[src.index("D = [f"):src.index("# CLEWS name")])   # V probes, unchanged
ALL = ["mert", "muq"]
def load(name, probe):
    J = json.load(open(f"results/{name}_eval.json"))["rows"]
    if probe == "V":
        Z = np.load(f"results/{name}_eval_emb.npz"); idx = {n: i for i, n in enumerate(Z["names"])}
        X = {k: probes[k].predict_proba(np.stack([Z[k][idx[f"{r['clip']}|{r['cond']}|{r['seed']}"]] for r in J])) for k in ALL}
    else:
        X = {k: np.array([r[f"{k}_probs"] for r in J]) for k in ALL}
    return J, X
def clip_values(name, probe, enc):
    J, X = load(name, probe); cell, src_ = {}, {}
    for r, p in zip(J, X[enc]):
        if r["cond"] == "neutral" or r["cond"] in D: cell.setdefault((r["clip"], r["cond"]), []).append(p); src_[r["clip"]] = r["true"]
    out = {}
    for c, s in src_.items():
        base = np.mean(cell[c, "neutral"], 0); g, h = [], []
        for t in D:
            if t != s and (c, t) in cell:
                m = np.mean(cell[c, t], 0); d = m - base; g.append(d[D.index(t)] - d[D.index(s)]); h.append(float(m.argmax() == D.index(t)))
        out[c] = (float(np.mean(g)), float(np.mean(h)), len(g))
    return out
def boot(v, w):
    ix = np.random.default_rng(0).integers(0, len(v), (50000, len(v)))
    return [float((v * w).sum() / w.sum()), [float(x) for x in np.percentile((v * w)[ix].sum(1) / w[ix].sum(1), [2.5, 97.5])]]
def mg(ds, ch): return [("gen_demo_old_adapter" if (ds, ch, s) == ("A", "mix", 0) else f"pivot_mg_{ds}_{ch}_s{s}") for s in range(3)]
G = {f"MusicGen adapter, {'full-mix' if ch == 'mix' else 'accompaniment'} chroma, {'A24' if ds == 'A' else 'V24'}": mg(ds, ch) for ds in "AV" for ch in ("mix", "acc")}
for st, lab in (("nofsq10", "cover-nofsq 1.0"), ("n05", "cover 1.0 noise .5"), ("n025", "cover 1.0 noise .25"), ("n015", "cover 1.0 noise .15"), ("n010", "cover 1.0 noise .1")):
    G[f"ACE adapter dose 5, {lab}, A24"] = [f"pivot_ace_{st}_s0", f"pivot_ace_{st}_s1"]; G[f"ACE static, {lab}, A24"] = [f"pivot_ace_{st}_static"]
for d in (8, 12): G[f"ACE adapter dose {d}, cover 1.0 noise .25, A24"] = [f"pivot_ace_n025d{d}_s0", f"pivot_ace_n025d{d}_s1"]
G["ACE adapter dose 5, cover 0.5, A24 (stored)"] = ["ace_era_gen_on_lora_aug_e24_dose5p0_s0", "ace_era_gen_on_lora_aug_e24_dose5p0_s1"]
G["ACE static, cover 0.5, A24 (stored)"] = ["ace_era_gen_on_lora_aug_e24_static_s0"]
G["ACE adapter dose 5, cover 0.5, V24"] = ["pivot_ace_cover05_s0_V24", "pivot_ace_cover05_s1_V24"]; G["ACE static, cover 0.5, V24"] = ["pivot_ace_cover05_static_V24"]
for ds in "AV":
    for ch in ("mix", "acc"): G[f"MusicGen shuffled-label control, {'full-mix' if ch == 'mix' else 'accompaniment'} chroma, {'A24' if ds == 'A' else 'V24'}"] = [f"pivot_shuf_{ds}_{ch}_s{s}" for s in range(3)]
G["ACE adapter dose 5, cover 1.0 noise .25, V24"] = ["pivot_ace_n025_s0_V24", "pivot_ace_n025_s1_V24"]; G["ACE static, cover 1.0 noise .25, V24"] = ["pivot_ace_n025_static_V24"]
G["MusicGen-Melody prompts, A24"] = ["pivot_prompt"]
for d in (1, 2, 3): G[f"ACE adapter dose {d}, cover 1.0 noise .25, A24"] = [f"pivot_ace_n025d{d}_s0", f"pivot_ace_n025d{d}_s1"]
for st, lab in (("c05", "cover 0.5"), ("n025", "cover 1.0 noise .25")):
    for ds, suf, nm in (("A", "", "A24"), ("V", "_V24", "V24")):
        G[f"ACE adapter dose 5, {lab}, seed set, {nm}"] = [f"pivot_acefix_{st}_s0{suf}", f"pivot_acefix_{st}_s1{suf}"]; G[f"ACE static, {lab}, seed set, {nm}"] = [f"pivot_acefix_{st}_static{suf}"]
for ds in "AV":
    for ge in (3, 10): G[f"MusicGen-Melody prompts, adapter inputs, ge {ge}, {'A24' if ds == 'A' else 'V24'}"] = [f"pivot_prompt6_ge{ge}_{ds}"]
G["MusicGen LEACE z adapter, full-mix chroma, A24"] = [f"pivot_leace_A_mix_s{s}" for s in range(3)]
for gm, ge in ((3, 3), (3, 6), (3, 15), (1, 10), (6, 10)): G[f"MusicGen adapter, guidance gm {gm} ge {ge}, A24"] = [f"pivot_guid_gm{gm}_ge{ge}_s{s}" for s in range(3)]
for st, lab in (("c05", "cover 0.5"), ("n025", "cover 1.0 noise .25")):
    for ds, suf, nm in (("A", "", "A24"), ("V", "_V24", "V24")):
        G[f"ACE adapter dose 5, {lab}, 4 training seeds, {nm}"] = [f"pivot_acefix_{st}_{a}{suf}" for a in ("s0", "s1", "s2", "s3")]
        for a in ("s2", "s3"): G[f"ACE adapter dose 5, {lab}, training seed {a[1]}, {nm}"] = [f"pivot_acefix_{st}_{a}{suf}"]
for m in ("base", "large"): G[f"SongEcho {m}, A24"] = [f"pivot_songecho_{m}"]
CONTENT = {"pivot_prompt": "gen"}
res = {}; lines = []
for lab, sets in G.items():
    v = {"sets": sets}
    try:
        for probe in "VA":
            for enc in ALL:
                runs = [clip_values(n, probe, enc) for n in sets]; clips = sorted(runs[0]); w = np.array([runs[0][c][2] for c in clips])
                for j, m in enumerate(("gap", "hit")): v[f"{probe}_{enc}_{m}"] = boot(np.array([np.mean([r[c][j] for r in runs]) for c in clips]), w)
                v[f"{probe}_{enc}_gap_per_run"] = [float(sum(r[c][0] * r[c][2] for c in r) / sum(r[c][2] for c in r)) for r in runs]
    except FileNotFoundError as e:
        lines.append(f"missing {lab}: {e.filename}"); continue
    for key in ("clews_top1", "clews_dist", "clews_remix_top1", "chroma_top1"):
        for grp in ("non_source", "neutral"):
            vals = [json.load(open(p))["summary"][grp][key][0] for n in sets if os.path.exists(p := f"results/eval_extra/pivot_content/{CONTENT.get(n, n)}.json")]
            v[f"{grp}_{key}"] = [float(np.mean(vals)), len(vals)] if vals else None
    res[lab] = v
    f = lambda k: f"{v[k][0]:+.3f} [{v[k][1][0]:+.3f},{v[k][1][1]:+.3f}]"
    c = lambda k: "  -  " if v[k] is None else f"{v[k][0]:.3f}"
    lines.append(f"{lab}\n   V gap MERT {f('V_mert_gap')} MuQ {f('V_muq_gap')} | A gap MERT {f('A_mert_gap')} MuQ {f('A_muq_gap')} | target top-1 V {v['V_mert_hit'][0]:.3f}/{v['V_muq_hit'][0]:.3f}\n"
                 f"   non-source: CLEWS {c('non_source_clews_top1')} dist {c('non_source_clews_dist')} chroma {c('non_source_chroma_top1')} remix {c('non_source_clews_remix_top1')} | neutral CLEWS {c('neutral_clews_top1')} | content sets {0 if v['non_source_clews_top1'] is None else v['non_source_clews_top1'][1]}/{len(sets)}")
json.dump(res, open("results/eval_extra/pivot_table.json", "w"), indent=1); open("results/eval_extra/pivot_table.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
