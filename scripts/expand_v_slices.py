"""Rebuild the V-probe feature files in the layout the scripts expect, from V_feature_slices.npz.

310_independent_probe.py, eval_extra/tradeoff_fig.py and eval_extra/pivot_table.py read only one layer of
emb/V_acccodec_norm.npy (MERT-v2, layer 22 of 24) and emb/V_muq_acccodec_norm.npy (MuQ, layer 9 of 13), all 4,746
clips of Discogs-VI-Sub (dataset V) in the row order of data/ex/dataset_V/manifest.csv. V_feature_slices.npz holds exactly
those two layers (float16, shape (4746, 1024)). This script writes arrays of the full shape ((4746, 24, 1024) and
(4746, 13, 1024), float16) with these layers filled in and ALL OTHER LAYERS SET TO ZERO, so the files are only valid for
the three scripts above.
usage: ERA_MARKET_ROOT=<repo> python scripts/expand_v_slices.py V_feature_slices.npz"""
import csv, os, sys, numpy as np
ROOT = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market"))
Z = np.load(sys.argv[1]); os.makedirs(f"{ROOT}/emb", exist_ok=True)
man = f"{ROOT}/data/ex/dataset_V/manifest.csv"
if os.path.exists(man):
    n = len(list(csv.DictReader(open(man))))
    assert n == len(Z["mert_L22"]), f"manifest has {n} rows, slices have {len(Z['mert_L22'])}: build dataset_V without --orig-only"
for key, name, layers, L in (("mert_L22", "V_acccodec_norm.npy", 24, 22), ("muq_L9", "V_muq_acccodec_norm.npy", 13, 9)):
    A = Z[key]; assert A.dtype == np.float16 and A.shape[1] == 1024, (A.dtype, A.shape)
    out = np.lib.format.open_memmap(f"{ROOT}/emb/{name}", mode="w+", dtype=np.float16, shape=(len(A), layers, 1024))
    out[:, L] = A; out.flush(); print(f"wrote emb/{name} {out.shape} (only layer {L} is filled)")
