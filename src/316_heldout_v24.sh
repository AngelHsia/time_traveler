#!/bin/bash
set -euo pipefail
cd "${ERA_MARKET_ROOT:-$HOME/era_market}"
R=$PWD
case "$1" in
  s0|s1) adapter=dose5p0_$1; dose=5.0 ;;
  static) adapter=static_s0; dose=1.0 ;;
  *) exit 1 ;;
esac
n=heldout_V24_$1
mkdir "$n"
export TMPDIR="$R/$n" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export ADAPTER_DS=V GENDIR="$n" ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s
unset YEARS CAPJSON YEAR_CAPTION GENSUF
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
sha256sum -c results/heldout_V24_freeze.sha256
(cd ext/ACE-Step-1.5 && "$R/venv_ace/bin/python" -u "$R/src/315_heldout_v24.py" gen --adapter "ace_era_adapter_on_lora_aug_e24_$adapter" --dose "$dose" --lora "$PWD/ace_lora_out_aug_e3/final" --scale 1.0 --strength 0.5 --outdir "$n" --seeds 0 1) > "logs/${n}_gen.log" 2>&1
test "$(find "$n" -name '*_acc.wav' | wc -l)" -eq 336
venv/bin/python -u src/315_heldout_v24.py probe --out "results/${n}_eval.json" --train_cond acccodec_norm --seeds 0 1 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json
venv/bin/python -u src/310_independent_probe.py "$n"
venv/bin/python -u src/315_heldout_v24.py acc acc --out "results/${n}_acc.json"
