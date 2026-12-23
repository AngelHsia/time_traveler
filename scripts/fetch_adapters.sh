#!/bin/bash
# Download the trained adapters of the report (GitHub Release asset), verify them and unpack them into the repository root:
# acestep -> ext/ACE-Step-1.5/..., musicgen -> lora/... (plus adapters/<name>.sha256 and adapters/<name>.PROVENANCE.txt).
# usage: bash scripts/fetch_adapters.sh [acestep|musicgen|all] [BASE_URL]      (BASE_URL may be a file:// folder holding the .tar.gz files)
set -e
WHAT=${1:-all}
BASE=${2:-https://github.com/AngelHsia/time_traveler/releases/download/v1.1}
cd "${ERA_MARKET_ROOT:-$PWD}"
case "$WHAT" in
  acestep|musicgen) LIST=$WHAT ;;
  all) LIST="acestep musicgen" ;;
  *) echo "usage: bash scripts/fetch_adapters.sh [acestep|musicgen|all] [BASE_URL]"; exit 1 ;;
esac
for K in $LIST; do
  case $K in
    acestep)  SHA=88bbcb0c383d401d034cdae1624edfb53f4803df99caaf0c80ce875f6320897a ;;
    musicgen) SHA=2d82d50dc7778bec3ca2df749e653ef52e452242a0dae963cb02e1233dfae4ec ;;
  esac
  curl -fL -o adapters_$K.tar.gz "$BASE/adapters_$K.tar.gz"
  echo "$SHA  adapters_$K.tar.gz" | sha256sum -c -
  tar -xzf adapters_$K.tar.gz --no-same-owner
  sha256sum -c --quiet adapters/$K.sha256 && echo "$K: all files verified"
done
