"""Frozen V24 selection and input routing. Run in ~/era_market. Never edit the reference scripts."""
import csv
import hashlib
import os
from pathlib import Path
import random
import sys

root = Path(__file__).resolve().parents[1]
results = root / 'results'
picked = results / 'heldout_V24_clips.txt'
decades = [f'{y}s' for y in range(1960,2020,10)]

def manifest(ds):
    with (root/f'data/ex/dataset_{ds}/manifest.csv').open() as f:
        return list(csv.DictReader(f))

def select():
    v = manifest('V')
    a = [r for r in manifest('A') if r['split']=='train']
    vt = [r for r in v if r['split']=='train']
    train = {r['sample_id'] for r in a+vt}
    cliques = {r['clique_id'] for r in vt}
    checks = {r['sha256'] for r in a}
    def sha(r):
        return hashlib.sha256((root/'data/ex/dataset_V'/r['audio_path']).read_bytes()).hexdigest()
    valid = [r for r in v if r['split']=='validation' and r['role']=='orig'
             and r['sample_id'] not in train and r['clique_id'] not in cliques]
    rng = random.Random(0)
    chosen = []
    for d in decades:
        pool = sorted([r for r in valid if r['label']==d],key=lambda r:r['sample_id'])
        chosen.extend(rng.sample(pool,4))
    ids = {r['sample_id'] for r in chosen}
    assert len(ids)==len({r['clique_id'] for r in chosen})==24
    hashes = {sha(r) for r in chosen}
    assert len(hashes)==24 and not hashes.intersection(checks)
    assert all(sha(r) not in hashes for r in vt)
    with picked.open('x') as f:
        f.write('\n'.join(r['sample_id']+','+r['label'] for r in chosen))
    print('Excluded training IDs, V training cliques and exact file matches.',len(a),len(vt),flush=True)
    print(picked.read_text(),flush=True)

def execute(stage):
    file = root/'src'/dict(gen='221_era_adapter_gen.py',probe='10_eval_gen.py',acc='311_content_refs.py')[stage]
    script = file.read_text()
    def replace(old,new):
        nonlocal script
        assert script.count(old)==1, old
        script = script.replace(old,new)
    if stage=='gen':
        assert os.environ['ADAPTER_DS']=='V'
        replace('f"{H}/gen/picked.txt"',repr(str(picked)))
    if stage=='probe':
        # Retain A probe fitting, only score generation rows. V has no A codec references.
        script = script[:script.index('    z = np.load(os.path.join(ROOT, "stems"')] + script[script.index('    for e in ERAS:',script.index('meta = []')):]
        script = script[:script.index('mixC = {')] + script[script.index('out = []',script.index('mixC = {')):]
        script = script[:script.index('    if e in ERAS:')] + script[script.index('    out.append(r)'):]
    if stage=='acc':
        replace('"stems", "A"', '"stems", "V"')
        script = script[:script.index('        y = np.load(os.path.join(ROOT, "stems_codec"')] + script[script.index('        for e in os.environ.get("ERAS"'):]
    sys.argv = [str(file)] + sys.argv[2:]
    exec(compile(script,str(file),'exec'),{'__name__':'__main__','__file__':str(file)})

if __name__=='__main__':
    if sys.argv[1]=='select':
        select()
    else:
        execute(sys.argv[1])
