"""Overnight job queue of the additional runs: one worker per GPU takes the next unclaimed job (lock directory per job). Every job generates, embeds with the probes (V24 through the 315 wrapper) and scores content.
usage (from ~/era_market): venv/bin/python src/eval_extra/pivot_night.py <gpu> [wait-for-file-substring]"""
import os, subprocess, sys, time
gpu = sys.argv[1]; E = "neutral,1960s,1970s,1980s,1990s,2000s,2010s"
env0 = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", HF_HUB_OFFLINE="1")
MG = "venv/bin/python -u src/eval_extra/pivot_musicgen_gen.py"
J = []   # (outdir, generation command, extra env, song set, decode seeds)
for d in (1, 2, 3):
    for arm in ("s0", "s1"):
        J.append((f"pivot_ace_n025d{d}_{arm}", f"venv_ace/bin/python -u src/eval_extra/pivot_ace_gen.py n025d{d} {arm}", {}, "A", "0"))
for st in ("c05", "n025"):
    for ds in "AV":
        for arm in ("s0", "s1", "static"):
            J.append((f"pivot_acefix_{st}_{arm}" + ("_V24" if ds == "V" else ""), f"venv_ace/bin/python -u src/eval_extra/pivot_ace_gen.py {st} {arm}", {"PIVOT_FIXSEED": "1", **({"PIVOT_DS": "V"} if ds == "V" else {})}, ds, "0"))
for ds in "AV":
    for ge in ("3", "10"):
        J.append((f"pivot_prompt6_ge{ge}_{ds}", f"venv/bin/python -u src/eval_extra/pivot_prompt_gen.py {ds} {ge} pivot_prompt6_ge{ge}_{ds}", {}, ds, "0"))
L = "A_eraz_mert_leacec0.0_s0"
for s, name in enumerate(("ax_ctrlc_pfx16", "ax_ctrlc_pfx16_s1", "ax_ctrlc_pfx16_s2")):
    pre = "" if s == 0 else f"venv/bin/python -u src/98_era_axis_lora.py --z {L} --name {name} --prefix 16 --seed {s} --steps 3000 --bs 8 --lr 1e-4 --pdrop 0.1 > logs/tr_{name}.log 2>&1 && "
    J.append((f"pivot_leace_A_mix_s{s}", pre + f"{MG} A mix {name} pivot_leace_A_mix_s{s}", {"MGZ": L}, "A", "0"))
for gm, ge in (("3", "3"), ("3", "6"), ("3", "15"), ("1", "10"), ("6", "10")):
    for s, name in enumerate(("ax_onehot_pfx16", "ax_onehot_pfx16_s1", "ax_onehot_pfx16_s2")):
        o = f"pivot_guid_gm{gm}_ge{ge}_s{s}"; J.append((o, f"{MG} A mix {name} {o}", {"MGGM": gm, "MGGE": ge}, "A", "0"))
for m in ("songecho_base", "songecho_large"):
    o = f"pivot_{m}"; J.append((o, f"(cd ext/Text-to-Music_control_family && SAO_PIPE=$(echo $HOME/.cache/huggingface/hub/models--fundwotsai2001--Text-to-Music_control_family/snapshots/5b01e10b009dc21a98294b848898426051b5a1a7) ../../venv_mcl/bin/python -u ../../src/100_songecho_sao.py --method {m.replace('songecho', 'SongEcho')} --outdir {o})", {}, "A", "0 1 2"))
if os.environ.get("NIGHT") == "2":   # second batch (18 Dec): adapter training seeds 2 and 3 (next consecutive, fixed in advance), decoding seed honoured
    J = [(f"pivot_acefix_{st}_{arm}" + ("_V24" if ds == "V" else ""), f"venv_ace/bin/python -u src/eval_extra/pivot_ace_gen.py {st} {arm}", {"PIVOT_FIXSEED": "1", **({"PIVOT_DS": "V"} if ds == "V" else {})}, ds, "0") for st in ("n025", "c05") for ds in "AV" for arm in ("s2", "s3")]
if len(sys.argv) > 2:   # start only after the job already running on this GPU has finished
    log, mark = sys.argv[2].split(":")
    while mark not in open(log).read(): time.sleep(60)
os.makedirs("logs/night_locks", exist_ok=True)
def run(cmd, log, env): return subprocess.call(f"{cmd} >> {log} 2>&1", shell=True, env=env)
for o, gen, extra, ds, seeds in J:
    try: os.mkdir(f"logs/night_locks/{o}")
    except FileExistsError: continue
    env = dict(env0, **extra); t = time.time(); print("START", o, flush=True)
    if run(gen, f"logs/{o}.log", env): print("FAIL gen", o, flush=True); continue
    probe = "src/10_eval_gen.py" if ds == "A" else "src/315_heldout_v24.py probe"
    if run(f"venv/bin/python {probe} --out results/{o}_eval.json --train_cond acccodec_norm --seeds {seeds} --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json", f"logs/{o}_eval.log", dict(env0, ERAS=E, GENDIR=o)): print("FAIL eval", o, flush=True)
    if run(f"venv/bin/python -u src/eval_extra/pivot_score.py {o}", f"logs/{o}_score.log", dict(env0, PYTHONPATH="src:pylibs_clews:ext/clews")): print("FAIL score", o, flush=True)
    print("DONE", o, f"{time.time() - t:.0f}s", flush=True)
print("WORKER_DONE", gpu, flush=True)
