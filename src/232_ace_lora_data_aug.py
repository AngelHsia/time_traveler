"""Quality/loudness counterfactual augmentation for the ACE-Step era LoRA (TODO: era vector should not carry loudness or bandwidth). Same training set as 136_ace_lora_data.py (1,026 labeled dataset-A TRAIN accompaniment stems, caption = era prompt of the clip's decade) but every clip gets a random gain (RMS drawn uniformly from -32 to -14 dBFS) and a random low-pass (cutoff drawn uniformly from {4, 6, 8, 10 kHz, none}, 8th-order Butterworth, zero-phase), drawn independently of the decade (seeded per clip id). Output ace_lora/data_aug/.
usage (from ~/era_market, main venv): python src/232_ace_lora_data_aug.py"""
import os, sys, json, zlib, numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, "src")
from common import ROOT, SR, manifest
import prompts_era
out = os.path.join(ROOT, "ace_lora", "data_aug"); os.makedirs(out, exist_ok=True); n = 0; log = []
for r in manifest("A"):
    if r["split"] != "train" or not r["label"]: continue
    sid = r["sample_id"]; rng = np.random.default_rng(zlib.crc32(sid.encode()))
    acc = np.load(os.path.join(ROOT, "stems", "A", sid + ".npz"))["accomp"].astype(np.float32)
    cut = rng.choice([4000, 6000, 8000, 10000, 0]); db = float(rng.uniform(-32, -14))
    if cut: acc = sosfiltfilt(butter(8, cut, fs=SR, output="sos"), acc).astype(np.float32)
    acc = acc * (10 ** (db / 20) / (np.sqrt((acc ** 2).mean()) + 1e-9)); acc = np.clip(acc, -1, 1)
    sf.write(os.path.join(out, sid + ".wav"), acc, SR); log.append({"id": sid, "decade": r["label"], "cutoff": int(cut), "rms_db": db})
    json.dump({"caption": prompts_era.ERAS[r["label"]], "lyrics": "[Instrumental]", "language": "unknown", "instrumental": True}, open(os.path.join(out, sid + ".json"), "w")); open(os.path.join(out, sid + ".lyrics.txt"), "w").write("[Instrumental]\n"); n += 1
json.dump(log, open(os.path.join(ROOT, "ace_lora", "aug_log.json"), "w")); print("clips", n)
