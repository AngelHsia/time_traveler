#!/bin/bash
# Create one of the virtual environments in the repository root (ERA_MARKET_ROOT). They are separate because their torch / numpy versions conflict.
# The *.lock.txt files (full freeze of the tested environment) are passed as constraints, so packages that the requirements do not pin keep their tested versions.
# usage: bash scripts/setup_envs.sh main|ace|mcl|stemfx|ess      (needs uv; ace and mcl also need `bash scripts/setup_external.sh code` first, mcl a Hugging Face login)
set -euo pipefail
ROOT=${ERA_MARKET_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"
case ${1:?main|ace|mcl|stemfx|ess} in
  main)  # CUDA 12.4 wheels (do not run on Blackwell GPUs); the tested versions are in requirements/main.lock.txt
    uv venv --python 3.11 venv
    uv pip install --python venv/bin/python --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1
    uv pip install --python venv/bin/python -r requirements/main.txt -c requirements/main.lock.txt ;;
  ace)  # requirements of the pinned ACE-Step checkout without flash-attn (compiled from source, not used), safetensors overridden to the version of the report runs
    t=$(mktemp -d); grep -v "^flash-attn; sys_platform == 'linux'" ext/ACE-Step-1.5/requirements.txt > "$t/req.txt"; echo "safetensors==0.8.0" > "$t/override.txt"
    uv venv --python 3.11 venv_ace
    uv pip install --python venv_ace/bin/python --index-strategy unsafe-best-match -r "$t/req.txt" --override "$t/override.txt" -r requirements/ace.txt -c requirements/ace.lock.txt ;;
  mcl)
    uv venv --python 3.11 venv_mcl
    uv pip install --python venv_mcl/bin/python --index-strategy unsafe-best-match -r requirements/mcl.txt -c requirements/mcl.lock.txt
    uv pip install --python venv_mcl/bin/python setuptools wheel cython
    uv pip install --python venv_mcl/bin/python --no-build-isolation "madmom @ git+https://github.com/YianLai0327/madmom.git@b6e8c41ca257761d821e7a9468e06d0d0445ebae"
    [ -d ext/MuseControlLite/checkpoints ] || (cd ext/MuseControlLite && ../../venv_mcl/bin/gdown 1Q9B333jcq1czA11JKTbM-DHANJ8YqGbP --folder) ;;   # checkpoints/ of MuseControlLite (Google Drive folder of its README)
  stemfx)
    uv venv --python 3.11 venv_stemfx
    uv pip install --python venv_stemfx/bin/python --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchaudio==2.5.1
    uv pip install --python venv_stemfx/bin/python -r requirements/stemfx.txt -c requirements/stemfx.lock.txt ;;
  ess)
    uv venv --python 3.11 venv_ess
    uv pip install --python venv_ess/bin/python -r requirements/essentia.txt -c requirements/essentia.lock.txt ;;
esac
