#!/bin/bash
# Shuffled-label control: train, generate (A24/V24, mix/accompaniment chroma), probe embeddings, content scores. usage (from ~/era_market): bash src/eval_extra/pivot_shuf.sh <gpu> <seed>
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1; s=$2
P="--train_cond acccodec_norm --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json"; E=neutral,1960s,1970s,1980s,1990s,2000s,2010s
venv/bin/python -u src/eval_extra/pivot_shuf_train.py $s > logs/tr_ax_shuf_pfx16_s$s.log 2>&1 || { echo FAIL train; exit 1; }
for ds in A V; do for ch in mix acc; do o=pivot_shuf_${ds}_${ch}_s$s
  venv/bin/python -u src/eval_extra/pivot_musicgen_gen.py $ds $ch ax_shuf_pfx16_s$s $o > logs/$o.log 2>&1 || { echo FAIL gen $o; continue; }
  if [ $ds = A ]; then ERAS=$E GENDIR=$o venv/bin/python src/10_eval_gen.py --out results/${o}_eval.json --seeds 0 $P > logs/${o}_eval.log 2>&1 || echo FAIL eval $o
  else ERAS=$E GENDIR=$o venv/bin/python src/315_heldout_v24.py probe --out results/${o}_eval.json --seeds 0 $P > logs/${o}_eval.log 2>&1 || echo FAIL eval $o; fi
  PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py $o > logs/${o}_score.log 2>&1 || echo FAIL score $o
done; done
echo SHUF_DONE
