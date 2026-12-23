#!/bin/bash
# usage (from ~/era_market): bash src/eval_extra/pivot_ace_sweep.sh <gpu> <setting:arm>...   generation + probe embeddings + content scores
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; shift
for j in "$@"; do IFS=: read st arm <<< "$j"; o=pivot_ace_${st}_$arm
  venv_ace/bin/python -u src/eval_extra/pivot_ace_gen.py $st $arm > logs/$o.log 2>&1 || { echo FAIL $o; continue; }
  ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=$o venv/bin/python src/10_eval_gen.py --out results/${o}_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json > logs/${o}_eval.log 2>&1
  PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py $o > logs/${o}_score.log 2>&1; touch $o.done
done
