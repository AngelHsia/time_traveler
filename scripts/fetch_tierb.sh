#!/bin/bash
# Download the Tier-B bundle (per-clip evaluation embeddings of every generated set and the V-probe feature slices),
# verify it, unpack it into the repository root and expand the V feature slices. Run from the repository root.
# usage: bash scripts/fetch_tierb.sh [URL]      (URL may also be a file:// path to a local copy)
set -e
URL=${1:-https://github.com/AngelHsia/time_traveler/releases/download/v1.0/tierB_bundle.tar.gz}
SHA=325723e7816e0d8fd05e3e5b6bd5e4584cb37f2ca1e94bf4031066ff36644538
cd "${ERA_MARKET_ROOT:-$PWD}"
curl -fL -o tierB_bundle.tar.gz "$URL"
echo "$SHA  tierB_bundle.tar.gz" | sha256sum -c -
tar -xzf tierB_bundle.tar.gz --no-same-owner          # results/*_eval.json, results/*_eval_emb.npz, V_feature_slices.npz
mkdir -p data/ex/dataset_V; [ -f data/ex/dataset_V/manifest.csv ] || cp data_lists/manifest_V.csv data/ex/dataset_V/manifest.csv
venv/bin/python scripts/expand_v_slices.py V_feature_slices.npz
