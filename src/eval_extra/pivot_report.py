"""Results tables (Era shift; Content preservation) with 24-clip bootstrap intervals and the trade-off figure, from stored files only.
usage (from ~/era_market): venv_mcl/bin/python src/eval_extra/pivot_report.py -> results/eval_extra/pivot_report.{md,png}"""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "results/eval_extra"
P = json.load(open(f"{R}/pivot_table.json")); T = json.load(open(f"{R}/tradeoff_clews.json"))["systems"]; C = json.load(open(f"{R}/clews_content.json"))["summary"]
CONTENT = {"pivot_prompt": "gen"}
def content(sets, grp):
    rows = []
    for n in sets:
        p = f"{R}/pivot_content/{CONTENT.get(n, n)}.json"
        if not os.path.exists(p): return None
        rows += [r for r in json.load(open(p))["rows"] if r["group"] == grp]
    clips = sorted({r["clip"] for r in rows}); w = np.array([sum(r["clip"] == c for r in rows) for c in clips]) / len(sets)
    ix = np.random.default_rng(0).integers(0, len(clips), (50000, len(clips))); out = {}
    for k, fn in {"top1": lambda r: r["clews"]["top1"], "dist": lambda r: r["clews"]["dist"], "remix": lambda r: r["clews_remix"]["top1"], "chroma": lambda r: r["chroma_top1"]}.items():
        v = np.array([np.mean([fn(r) for r in rows if r["clip"] == c]) for c in clips])
        out[k] = (float((v * w).sum() / w.sum()), np.percentile((v * w)[ix].sum(1) / w[ix].sum(1), [2.5, 97.5]))
    return out
s = lambda x: f"{x[0]:+.3f} [{x[1][0]:+.3f}, {x[1][1]:+.3f}]"
u = lambda x: f"{x[0]:.3f} [{x[1][0]:.3f}, {x[1][1]:.3f}]"
era = ["| System | MERT-v2 gap [95% CI] | MuQ gap [95% CI] | target top-1, MERT-v2 [CI] | target top-1, MuQ [CI] |", "|---|---|---|---|---|"]
con = ["| System | CLEWS acc top-1 [CI] | dist | neutral top-1 [CI] | remix top-1 [CI] | chroma-DTW acc top-1 [CI] |", "|---|---|---:|---|---|---|"]
pts = {}
for lab, v in P.items():
    era.append(f"| {lab} | {s(v['V_mert_gap'])} | {s(v['V_muq_gap'])} | {u(v['V_mert_hit'])} | {u(v['V_muq_hit'])} |")
    a, n = content(v["sets"], "non_source"), content(v["sets"], "neutral")
    if a:
        con.append(f"| {lab} | {u(a['top1'])} | {a['dist'][0]:.2f} | {u(n['top1'])} | {u(a['remix'])} | {u(a['chroma'])} |")
        pts[lab] = (a["top1"], v["V_mert_gap"], v["V_muq_gap"])
for key, lab in (("musecontrollite", "MuseControlLite, A24"), ("stemfx_gen", "StemFX, A24"), ("stemfx_contrast", "StemFX contrast, A24")):
    v, a, n, r = T[key], C[f"{key}|acc|acc"]["non_source"], C[f"{key}|acc|acc"]["neutral"], C[f"{key}|remix|mix"]["non_source"]
    era.append(f"| {lab} | {s((v['mert'], v['mert_ci']))} | {s((v['muq'], v['muq_ci']))} | n/c | n/c |")
    d = a["dist"][0] if isinstance(a["dist"], list) else a["dist"]
    con.append(f"| {lab} | {u((a['top1'], a['top1_ci95']))} | {d:.2f} | {u((n['top1'], n['top1_ci95']))} | {u((r['top1'], r['top1_ci95']))} | n/c |")
    pts[lab] = ((a["top1"], a["top1_ci95"]), (v["mert"], v["mert_ci"]), (v["muq"], v["muq_ci"]))
for key, lab, chroma in (("anchor_real_cover_V", "Anchor: real covers (V validation)", "0.206 [0.175, 0.240]"), ("anchor_codec_roundtrip", "Anchor: EnCodec round trip", "1.000")):
    a, r = C[f"{key}|acc|acc"], C[f"{key}|remix|mix"]; a = a[next(iter(a))]; r = r[next(iter(r))]
    d = a["dist"][0] if isinstance(a["dist"], list) else a["dist"]
    con.append(f"| {lab} | {u((a['top1'], a['top1_ci95']))} | {d:.2f} | - | {u((r['top1'], r['top1_ci95']))} | {chroma} |")
open(f"{R}/pivot_report.md", "w").write("# Results tables (non-source requests; probes trained on dataset-V originals; 24-clip bootstrap)\n\nn/c = not computed. A24 = development clips, V24 = held-out clips.\n\n## Era shift\n\n" + "\n".join(era) + "\n\n## Content preservation\n\n" + "\n".join(con) + "\n")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
fig.subplots_adjust(left=.06, right=.99, top=.93, bottom=.26, wspace=.05)
sweep = [f"ACE adapter dose 5, cover 0.5, A24 (stored)"] + [f"ACE adapter dose 5, {x}, A24" for x in ("cover 1.0 noise .1", "cover 1.0 noise .15", "cover 1.0 noise .25", "cover 1.0 noise .5")]
static = [f"ACE static, cover 0.5, A24 (stored)"] + [f"ACE static, {x}, A24" for x in ("cover 1.0 noise .1", "cover 1.0 noise .15", "cover 1.0 noise .25", "cover 1.0 noise .5")]
single = [("ACE adapter dose 5, cover-nofsq 1.0, A24", "D", "#b75222", "ACE cover-nofsq"), ("ACE adapter dose 8, cover 1.0 noise .25, A24", "^", "#b75222", "ACE noise .25, dose 8"),
          ("ACE adapter dose 12, cover 1.0 noise .25, A24", "v", "#b75222", "ACE noise .25, dose 12"), ("ACE adapter dose 5, cover 1.0 noise .25, V24", "*", "#b75222", "ACE noise .25, V24"),
          ("MusicGen adapter, full-mix chroma, A24", "o", "#166085", "MusicGen, mix chroma, A24"), ("MusicGen adapter, accompaniment chroma, A24", "s", "#166085", "MusicGen, acc chroma, A24"),
          ("MusicGen adapter, full-mix chroma, V24", "P", "#166085", "MusicGen, mix chroma, V24"), ("MusicGen adapter, accompaniment chroma, V24", "X", "#166085", "MusicGen, acc chroma, V24"),
          ("MusicGen-Melody prompts, A24", "h", "#555555", "MusicGen-Melody prompts"), ("MusicGen-Melody prompts, adapter inputs, ge 10, A24", "H", "#555555", "MusicGen-Melody prompts, adapter inputs"), ("SongEcho base, A24", "d", "#555555", "SongEcho base"), ("SongEcho large, A24", "D", "#555555", "SongEcho large"), ("MuseControlLite, A24", "<", "#555555", "MuseControlLite"), ("StemFX, A24", ">", "#555555", "StemFX"), ("StemFX contrast, A24", "p", "#555555", "StemFX contrast"), ("MusicGen shuffled-label control, full-mix chroma, A24", "o", "#999999", "MusicGen shuffled labels, A24"), ("MusicGen shuffled-label control, full-mix chroma, V24", "P", "#999999", "MusicGen shuffled labels, V24")]
for ax, j, title in zip(axes, (1, 2), ("MERT-v2 probe", "MuQ probe")):
    ax.axvline(1 / 24, color="#9aa5ad", ls=":", lw=1); ax.axvline(C["anchor_real_cover_V|acc|acc"][next(iter(C["anchor_real_cover_V|acc|acc"]))]["top1"], color="#2e7d32", ls="--", lw=1); ax.axhline(0, color="#9aa5ad", lw=1)
    for names, col, ls, lab in ((sweep, "#b75222", "-", "ACE adapter: cover 0.5, noise .1 / .15 / .25 / .5"), (static, "#999999", "--", "ACE static, same settings")):
        q = [pts[n] for n in names if n in pts]
        ax.errorbar([p[0][0] for p in q], [p[j][0] for p in q], yerr=np.array([[p[j][0] - p[j][1][0], p[j][1][1] - p[j][0]] for p in q]).T, color=col, ls=ls, marker="o", ms=5, lw=1.4, capsize=0, elinewidth=.8, label=lab)
    for n, m, col, lab in single:
        if n in pts:
            p = pts[n]; ax.errorbar(p[0][0], p[j][0], yerr=[[p[j][0] - p[j][1][0]], [p[j][1][1] - p[j][0]]], color=col, marker=m, ms=9, ls="none", elinewidth=.8, label=lab)
    ax.set_title(title, weight="bold"); ax.set_xlim(-.04, 1.04); ax.grid(color="#e8edf0"); ax.set_xlabel("CLEWS accompaniment top-1 (dotted: chance; dashed green: real covers)")
axes[0].set_ylabel("Era gap, non-source requests")
axes[0].legend(loc="upper center", bbox_to_anchor=(1.02, -.12), ncol=4, fontsize=8, frameon=False)
fig.savefig(f"{R}/pivot_report.png", dpi=180)
print("\n".join(era)); print(); print("\n".join(con))
