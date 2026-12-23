"""MusicGen-Melody era adapter generation (src/99b_era_axis_gen.py, recipe of the plotted system: gm 3, ge 10, HPCP chroma) with two inputs switched by argument: the song set (A development 24 or frozen V24) and the chroma source (full mix, as before, or accompaniment stem only). The reference script is patched in memory, never edited.
usage (from ~/era_market): venv/bin/python src/eval_extra/pivot_musicgen_gen.py <A|V> <mix|acc> <adapter name> <outdir>"""
import os, sys
ds, chroma, name, outdir = sys.argv[1:]
root = os.getcwd(); sys.path.insert(0, f"{root}/src")
picked = f"{root}/gen/picked.txt" if ds == "A" else f"{root}/results/heldout_V24_clips.txt"
hpcp = "emb/hpcp_chroma" if (ds, chroma) == ("A", "mix") else f"emb/hpcp_pivot/{ds}_{chroma}"
script = open(f"{root}/src/99b_era_axis_gen.py").read()
def rep(old, new):
    global script
    assert script.count(old) == 1, old
    script = script.replace(old, new)
rep('ids = [l.split(",")[0] for l in open(os.path.join(G, "picked.txt")).read().split("\\n")]', f'ids = [l.split(",")[0] for l in open({picked!r}).read().split("\\n") if l]')
rep('shutil.copy(os.path.join(G, "picked.txt"), os.path.join(out, "picked.txt"))', f'shutil.copy({picked!r}, os.path.join(out, "picked.txt"))')
rep('os.path.join(ROOT, "emb", "hpcp_chroma", s + ".npy")', f'os.path.join(ROOT, {hpcp!r}, s + ".npy")')
rep('mix = sf.read(rows[s]["path"], dtype="float32")[0]; z = np.load(os.path.join(ROOT, "stems", "A", s + ".npz"))', f'mix = sf.read(rows[s]["path"] if {ds!r} == "A" else os.path.join(ROOT, "data/ex/dataset_V/audio", s + ".wav"), dtype="float32")[0]; z = np.load(os.path.join(ROOT, "stems", {ds!r}, s + ".npz"))')
os.environ["HPCP_CHROMA"] = "1"
sys.argv = ["99b", "--name", name, "--z", os.environ.get("MGZ", "A_eraz_onehot_s0"), "--gm", os.environ.get("MGGM", "3"), "--ge", os.environ.get("MGGE", "10"), "--outdir", outdir, "--seeds", "0", "--eras", "neutral", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s"]
exec(compile(script, "99b_era_axis_gen.py", "exec"), {"__name__": "__main__", "__file__": f"{root}/src/99b_era_axis_gen.py"})
