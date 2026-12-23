#!/bin/bash
# Probe embeddings (10_eval_gen.py; V24 sets through the 315 wrapper) and content scores of the MusicGen pivot runs and the prompt baseline. usage (from ~/era_market): bash src/eval_extra/pivot_eval.sh <gpu>
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
P="--train_cond acccodec_norm --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json"; E=neutral,1960s,1970s,1980s,1990s,2000s,2010s; D=""
for ds in A V; do for ch in mix acc; do for s in 0 1 2; do o=pivot_mg_${ds}_${ch}_s$s; [ $ds$ch$s = Amix0 ] && continue; D="$D $o"
  if [ $ds = A ]; then ERAS=$E GENDIR=$o venv/bin/python src/10_eval_gen.py --out results/${o}_eval.json --seeds 0 $P > logs/${o}_eval.log 2>&1 || echo FAIL $o
  else ERAS=$E GENDIR=$o venv/bin/python src/315_heldout_v24.py probe --out results/${o}_eval.json --seeds 0 $P > logs/${o}_eval.log 2>&1 || echo FAIL $o; fi; done; done; done
ERAS=neutral,1960s,1980s,2010s GENDIR=gen venv/bin/python src/10_eval_gen.py --out results/pivot_prompt_eval.json --seeds 0 1 2 $P > logs/pivot_prompt_eval.log 2>&1 || echo FAIL prompt
PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py $D ace_era_gen_on_lora_aug_e24_dose5p0_s0 ace_era_gen_on_lora_aug_e24_dose5p0_s1 heldout_V24_s0 heldout_V24_s1 heldout_V24_static > logs/pivot_score_mg.log 2>&1 || echo FAIL score
venv/bin/python src/eval_extra/pivot_table.py > logs/pivot_table.log 2>&1 || echo FAIL table
echo EVAL_DONE
