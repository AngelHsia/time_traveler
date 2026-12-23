#!/bin/bash
# usage (from ~/era_market): bash src/eval_extra/pivot_ace_v24.sh <gpu>
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
for arm in s0 s1 static; do o=pivot_ace_n025_${arm}_V24
  PIVOT_DS=V venv_ace/bin/python -u src/eval_extra/pivot_ace_gen.py n025 $arm > logs/$o.log 2>&1 || { echo FAIL $o; continue; }
  ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=$o venv/bin/python src/315_heldout_v24.py probe --out results/${o}_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json > logs/${o}_eval.log 2>&1 || echo FAIL eval $o
  PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py $o > logs/${o}_score.log 2>&1 || echo FAIL score $o
done
venv/bin/python src/eval_extra/pivot_table.py > logs/pivot_table.log 2>&1 || echo FAIL table
echo V24_DONE
