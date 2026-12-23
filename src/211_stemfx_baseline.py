"""Production-only decade baseline with StemFX (arXiv 2607.15634; pip package stemfx 0.2.0, venv_stemfx).
For each of the 24 evaluation songs (gen/picked.txt, dataset A validation, 30 s original mix at 24 kHz mono, upsampled to 44.1 kHz stereo): separate 4 stems (SCNet), embed the 10 s centre crop, predict the FX chain that moves the song embedding toward a per-decade prototype (mean L2-normalised embedding of the labelled dataset-A TRAIN clips of that decade; conditions 1960s..2010s) or toward itself (condition neutral), apply the chain to the full 30 s stems (multiafx), sum, loudness-normalise (-23 LUFS as in stemfx), resample to 24 kHz mono, RMS-match to the original mix. The notes, melody and timing are unchanged by construction.
Output <outdir>/<id>_<era>_s0_remix.wav (full mix) and _acc.wav (non-vocal stems only, RMS-matched to the original accompaniment; the era read-out uses acc) (greedy decoding, deterministic, one seed) + picked.txt + chains.json. Read-out: ERAS=neutral,1960s,...,2010s GENDIR=<outdir> python src/10_eval_gen.py --seeds 0 ... then 78_six_decades.py.
--mode contrast uses a contrast direction (decade mean minus all-decade mean) because the decade mean embeddings are nearly identical (cosine .96-.998); --mode nn uses the k nearest same-decade reference clips of each song.
usage (from ~/era_market, one idle GPU): CUDA_VISIBLE_DEVICES=<g> venv_stemfx/bin/python src/211_stemfx_baseline.py --outdir stemfx_gen [--nref 0]"""
import os, sys, json, argparse, numpy as np, pandas as pd, torch, torchaudio, soundfile as sf
import stemfx
from stemfx.api import STEM_NAMES, SAMPLE_RATE, _loudness_normalize
from multiafx import FXChain
ap = argparse.ArgumentParser(); ap.add_argument("--outdir", required=True); ap.add_argument("--nref", type=int, default=0, help="max reference clips per decade (0 = all)"); ap.add_argument("--mode", default="proto", choices=["proto", "contrast", "nn"], help="proto: decade mean embedding; contrast: decade mean minus all-decade mean, renormalised and added to the song embedding; nn: mean of the k reference clips of the decade nearest to the song"); ap.add_argument("--k", type=int, default=10); ap.add_argument("--alpha", type=float, default=1.0); a = ap.parse_args()
H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); SR = 24000; AD = f"{H}/data/ex/dataset_A"
ids = [l.split(",")[0] for l in open(f"{H}/gen/picked.txt").read().split("\n") if l]
out = os.path.join(H, a.outdir); os.makedirs(out, exist_ok=True); open(os.path.join(out, "picked.txt"), "w").write(open(f"{H}/gen/picked.txt").read())
model = stemfx.load(device="cuda"); sep = model._get_separator(); dev = model._device
def load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True); x = torch.from_numpy(w.T.copy()); x = torchaudio.functional.resample(x, sr, SAMPLE_RATE)
    return x.repeat(2, 1) if x.shape[0] == 1 else x[:2]
def crop10(x):
    n = 10 * SAMPLE_RATE; s = max(0, (x.shape[1] - n) // 2); return x[:, s:s + n]
def embed_stems(st): return model.embed({k: crop10(v) for k, v in st.items()})
man = pd.read_csv(f"{AD}/manifest.csv"); tr = man[(man.split == "train") & man.label.notna() & (man.label.astype(str) != "")]
cache = f"{H}/emb/stemfx_ref_A_train.npz"; protos = {}
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); E, L = z["E"], z["L"]
else:
    E, L = [], []
    for _, r in tr.iterrows():
        e = embed_stems(sep.separate(load(f"{AD}/{r.audio_path}"))); E.append(e.cpu().numpy()); L.append(str(r.label))
    E, L = np.stack(E), np.array(L); os.makedirs(f"{H}/emb", exist_ok=True); np.savez(cache, E=E, L=L)
En = E / np.linalg.norm(E, axis=1, keepdims=True)
for d in sorted(set(L)):
    m = E[L == d]; m = m[:a.nref] if a.nref else m; p = torch.from_numpy(m.mean(0)); protos[d] = torch.nn.functional.normalize(p, dim=0).to(dev); print("proto", d, len(m), flush=True)
chains = {}
for s in ids:
    mix = load(f"{AD}/audio/{s}.wav"); ref_rms = float(mix.mean(0).pow(2).mean().sqrt()); acc_rms = float(np.sqrt((np.load(f"{H}/stems/A/{s}.npz")["accomp"].astype(np.float32) ** 2).mean())); st = sep.separate(mix); e0 = embed_stems(st)
    for era in ["neutral"] + list(protos):
        fp = os.path.join(out, f"{s}_{era}_s0")
        if os.path.exists(fp + "_remix.wav"): continue
        if era == "neutral": tgt = e0
        elif a.mode == "proto": tgt = protos[era]
        elif a.mode == "contrast":
            allm = torch.nn.functional.normalize(torch.stack(list(protos.values())).mean(0), dim=0); dv = torch.nn.functional.normalize(protos[era] - allm, dim=0); tgt = torch.nn.functional.normalize(e0 + a.alpha * dv, dim=0)
        else:
            Er = torch.from_numpy(En[L == era]).to(dev); sim = Er @ e0; tgt = torch.nn.functional.normalize(Er[sim.topk(a.k).indices].mean(0), dim=0)
        ch = model.transfer(e0, tgt); chains[f"{s}_{era}"] = ch; proc = {}
        for k in STEM_NAMES:
            x = st[k].cpu().numpy().astype(np.float32); steps = ch.get(k, [])
            if steps: x = FXChain(steps)(x, SAMPLE_RATE)
            proc[k] = _loudness_normalize(torch.from_numpy(x), -23.0)
        m = sum(proc.values()); pk = m.abs().max(); m = m * (0.95 / pk) if pk > 0.95 else m; m = _loudness_normalize(m, -23.0)
        g = torchaudio.functional.resample(m.mean(0, keepdim=True), SAMPLE_RATE, SR)[0].numpy()[:30 * SR]; g = np.pad(g, (0, 30 * SR - len(g))); g = g * (ref_rms / (np.sqrt((g ** 2).mean()) + 1e-9))
        sf.write(fp + "_remix.wav", np.clip(g, -1, 1), SR)
        am = sum(proc[k] for k in STEM_NAMES if k != "vocals"); am = torchaudio.functional.resample(am.mean(0, keepdim=True), SAMPLE_RATE, SR)[0].numpy()[:30 * SR]; am = np.pad(am, (0, 30 * SR - len(am))); am = am * (acc_rms / (np.sqrt((am ** 2).mean()) + 1e-9)); sf.write(fp + "_acc.wav", np.clip(am, -1, 1), SR); print(s, era, sum(len(v) for v in ch.values()), "effects", flush=True)
json.dump(chains, open(os.path.join(out, "chains.json"), "w"))
print("done")
