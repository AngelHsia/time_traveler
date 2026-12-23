"""HPCP chroma (recipe of src/143_hpcp_chroma.py) for the pivot runs: accompaniment stem of the A development and V24 clips, and the full mix of the V24 clips.
usage (from ~/era_market, venv_ess): python src/eval_extra/pivot_hpcp.py -> emb/hpcp_pivot/{A_acc,V_acc,V_mix}/<id>.npy"""
import os, sys, numpy as np, essentia.standard as es
sys.path.insert(0, "src"); from common import ROOT, manifest
src = open(f"{ROOT}/src/143_hpcp_chroma.py").read()
body = src[src.index("    y = es.MonoLoader"):src.index('print("done")')]
ns = {"es": es, "np": np}
exec("def chroma(r, fp):\n    T = 235\n" + body, ns)
rs = es.Resample(inputSampleRate=24000, outputSampleRate=44100)
for ds, pk in (("A", "gen/picked.txt"), ("V", "results/heldout_V24_clips.txt")):
    rows = {r["sample_id"]: r for r in manifest("A")} if ds == "A" else None
    for s in [l.split(",")[0] for l in open(f"{ROOT}/{pk}").read().split("\n") if l]:
        d = f"{ROOT}/emb/hpcp_pivot/{ds}_acc"; os.makedirs(d, exist_ok=True)
        acc = np.load(f"{ROOT}/stems/{ds}/{s}.npz")["accomp"].astype(np.float32); import soundfile as sf; tmp = f"{d}/{s}.wav"; sf.write(tmp, acc, 24000)
        ns["chroma"]({"path": tmp}, f"{d}/{s}.npy"); os.remove(tmp)
        if ds == "V":
            d = f"{ROOT}/emb/hpcp_pivot/V_mix"; os.makedirs(d, exist_ok=True); ns["chroma"]({"path": f"{ROOT}/data/ex/dataset_V/audio/{s}.wav"}, f"{d}/{s}.npy")
print("done")
