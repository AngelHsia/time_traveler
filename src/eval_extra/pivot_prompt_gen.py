"""Matched MusicGen-Melody text-prompt baseline: src/61_triple_guidance.py (no adapter) with the inputs of the adapter runs (HPCP chroma of the full mix, six decades + neutral, decode seed 0), on the development or the frozen V24 clips. gm = ge is standard guidance with the decade prompt; ge 10 matches the adapter guidance. The reference script is patched in memory, never edited.
usage (from ~/era_market): venv/bin/python src/eval_extra/pivot_prompt_gen.py <A|V> <ge> <outdir>"""
import os, sys
ds, ge, outdir = sys.argv[1:]
root = os.getcwd(); sys.path.insert(0, f"{root}/src")
picked = f"{root}/gen/picked.txt" if ds == "A" else f"{root}/results/heldout_V24_clips.txt"
hpcp = "emb/hpcp_chroma" if ds == "A" else "emb/hpcp_pivot/V_mix"
script = open(f"{root}/src/61_triple_guidance.py").read()
def rep(old, new):
    global script
    assert script.count(old) == 1, old
    script = script.replace(old, new)
rep('ids = [l.split(",")[0] for l in open(os.path.join(G, "picked.txt")).read().split("\\n")]', f'ids = [l.split(",")[0] for l in open({picked!r}).read().split("\\n") if l]')
rep('open(os.path.join(G, "picked.txt")).read()); work' if False else 'shutil.copy(os.path.join(G, "picked.txt"), os.path.join(out, "picked.txt"))', f'shutil.copy({picked!r}, os.path.join(out, "picked.txt"))')
rep('mix = sf.read(rows[s]["path"], dtype="float32")[0]; z = np.load(os.path.join(ROOT, "stems", "A", s + ".npz"))', f'mix = sf.read(rows[s]["path"] if {ds!r} == "A" else os.path.join(ROOT, "data/ex/dataset_V/audio", s + ".wav"), dtype="float32")[0]; z = np.load(os.path.join(ROOT, "stems", {ds!r}, s + ".npz"))')
rep('torch.manual_seed(seed)', f'feat = torch.from_numpy(np.load(os.path.join(ROOT, {hpcp!r}, s + ".npy")))[None]; inp["input_features"] = feat.repeat(2, 1, 1).to("cuda").half(); torch.manual_seed(seed)')
os.environ["NEUTRAL_SRC"] = "no_neutral_source"; os.environ.pop("LORA", None)
sys.argv = ["61", "--gm", "3", "--ge", ge, "--outdir", outdir, "--seeds", "0", "--eras", "neutral", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
exec(compile(script, "61_triple_guidance.py", "exec"), {"__name__": "__main__", "__file__": f"{root}/src/61_triple_guidance.py"})
