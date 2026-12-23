"""ACE-Step era adapter generation (src/221_era_adapter_gen.py, headline recipe: augmented LoRA, dose 5 or static at dose 1, neutral caption, seed 0) with a source-preserving input path. The reference script is patched in memory, never edited.
settings: nofsq10 = task cover-nofsq, strength 1.0; n05 = task cover, strength 1.0, cover_noise_strength 0.5; n025 = the same with 0.25.
usage (from ~/era_market): venv_ace/bin/python src/eval_extra/pivot_ace_gen.py <nofsq10|n05|n025> <s0|s1|static>"""
import os, sys
setting, arm = sys.argv[1:]
H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market"))
base, _, over = setting.partition("d")   # optional generation dose after "d", e.g. n025d8
task, noise = {"nofsq10": ("cover-nofsq", 0.0), "n05": ("cover", 0.5), "n025": ("cover", 0.25), "n015": ("cover", 0.15), "n010": ("cover", 0.1), "c05": ("cover", 0.0)}[base]
adapter, dose = {"s0": ("dose5p0_s0", 5.0), "s1": ("dose5p0_s1", 5.0), "static": ("static_s0", 1.0), "s2": ("dose5p0_s2", 5.0), "s3": ("dose5p0_s3", 5.0)}[arm]
if over: assert arm != "static"; dose = float(over)
script = open(f"{H}/src/221_era_adapter_gen.py").read()
old = 'task_type="cover",'
assert script.count(old) == 1
script = script.replace(old, f'task_type={task!r}, cover_noise_strength={noise},')
fix = os.environ.get("PIVOT_FIXSEED") == "1"   # honour params.seed (GenerationConfig defaults to use_random_seed=True, which ignores it)
if fix:
    old = 'GenerationConfig(batch_size=1, audio_format="wav")'; assert script.count(old) == 1; script = script.replace(old, 'GenerationConfig(batch_size=1, audio_format="wav", use_random_seed=False)')
v24 = os.environ.get("PIVOT_DS") == "V"   # frozen V24 clips instead of the development 24, as in src/315_heldout_v24.py
if v24:
    os.environ["ADAPTER_DS"] = "V"; old = 'f"{H}/gen/picked.txt"'; assert script.count(old) == 1; script = script.replace(old, repr(f"{H}/results/heldout_V24_clips.txt"))
lora = f"{H}/ext/ACE-Step-1.5/ace_lora_out_aug_e3/final"
sys.argv = ["221", "--adapter", f"{H}/ext/ACE-Step-1.5/ace_era_adapter_on_lora_aug_e24_{adapter}", "--dose", str(dose), "--lora", lora, "--strength", "0.5" if base == "c05" else "1.0", "--outdir", ("pivot_acefix_" if fix else "pivot_ace_") + f"{setting}_{arm}" + ("_V24" if v24 else ""), "--seeds", "0"]
os.chdir(f"{H}/ext/ACE-Step-1.5")
exec(compile(script, "221_era_adapter_gen.py", "exec"), {"__name__": "__main__", "__file__": f"{H}/src/221_era_adapter_gen.py"})
