#!/bin/bash
# Fetch the external code and data-independent assets at the revisions used for the report (see THIRD_PARTY.md). Run from anywhere; the target is
# ERA_MARKET_ROOT (default: the repository root). Steps: code (clone), pylibs (CLEWS python deps), clews (checkpoint), t2m (Hugging Face snapshot).
# usage: bash scripts/setup_external.sh [code] [pylibs] [clews] [t2m]      (no argument = code pylibs clews)
set -euo pipefail
ROOT=${ERA_MARKET_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; export ERA_MARKET_ROOT=$ROOT; cd "$ROOT"
steps=${*:-code pylibs clews}
clone_at() {  # url dir rev
  if [ ! -d "ext/$2/.git" ]; then git clone -q "$1" "ext/$2"; fi
  git -C "ext/$2" fetch -q origin "$3" 2>/dev/null || true
  git -C "ext/$2" checkout -q "$3"; echo "ext/$2 @ $(git -C ext/$2 rev-parse HEAD)"
}
for s in $steps; do case $s in
  code) mkdir -p ext
        clone_at https://github.com/ace-step/ACE-Step-1.5 ACE-Step-1.5 ca1e85fe9430179831e6bc6be790c332190a3866
        clone_at https://github.com/sony/clews.git clews 517de18676e08799b51c6597a0f2af61f7a70799
        clone_at https://github.com/fundwotsai2001/MuseControlLite.git MuseControlLite 306f561f790b397824259c73bd41fb2acb23a73a ;;
  pylibs) # the CLEWS scripts put pylibs_clews on PYTHONPATH (omegaconf, einops, nnAudio, antlr4, yaml)
        uv pip install --python venv/bin/python --target pylibs_clews --no-deps -r requirements/clews_pylibs.txt ;;
  clews) "${ERA_PYTHON:-venv/bin/python}" scripts/fetch_clews_checkpoint.py ;;
  t2m)  # SongEcho / MuseControlLite adapters; the Stable Audio Open base model is gated: accept its terms and run `huggingface-cli login` first
        venv/bin/python - <<'P'
import os
from huggingface_hub import snapshot_download
root = os.environ["ERA_MARKET_ROOT"]; rev = "5b01e10b009dc21a98294b848898426051b5a1a7"
p = snapshot_download("fundwotsai2001/Text-to-Music_control_family", revision=rev); d = os.path.join(root, "ext", "Text-to-Music_control_family")
# a real directory of per-file links (not one link to the snapshot): the jobs `cd ext/Text-to-Music_control_family` and then use ../../ paths
for dp, _, fns in os.walk(p):
    sub = os.path.join(d, os.path.relpath(dp, p)); os.makedirs(sub, exist_ok=True)
    for f in fns:
        if not os.path.lexists(os.path.join(sub, f)): os.symlink(os.path.join(dp, f), os.path.join(sub, f))
print(d, "->", p)
P
        ;;
  *) echo "unknown step $s"; exit 1 ;;
esac; done
