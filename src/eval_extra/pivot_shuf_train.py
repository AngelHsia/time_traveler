"""Shuffled-label control of the MusicGen-Melody era adapter: src/98_era_axis_lora.py with the recipe of ax_onehot_pfx16 unchanged, except that the decade condition z is permuted among the TRAIN clips (label counts kept, pairing with the audio broken). The reference script is patched in memory, never edited.
usage (from ~/era_market): venv/bin/python src/eval_extra/pivot_shuf_train.py <training seed>"""
import os, sys
seed = sys.argv[1]; root = os.getcwd(); sys.path.insert(0, f"{root}/src")
script = open(f"{root}/src/98_era_axis_lora.py").read()
old = "Zn = (Zall - zm) / zs; "
assert script.count(old) == 1
script = script.replace(old, old + "Zn[trI] = Zn[np.random.default_rng(1000 + a.seed).permutation(trI)]; print('shuffled labels: unchanged', float((Zn[trI] == ((Zall - zm) / zs)[trI]).all(1).mean()), flush=True); ")
sys.argv = ["98", "--z", "A_eraz_onehot_s0", "--name", f"ax_shuf_pfx16_s{seed}", "--prefix", "16", "--seed", seed, "--steps", "3000", "--bs", "8", "--lr", "1e-4", "--pdrop", "0.1"]
exec(compile(script, "98_era_axis_lora.py", "exec"), {"__name__": "__main__", "__file__": f"{root}/src/98_era_axis_lora.py"})
