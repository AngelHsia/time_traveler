#!/bin/bash
# Regeneration of the frozen V24 runs at cover strength 0.5 (recipe of src/316_heldout_v24.sh, audio not kept there) for the content scores. usage (from ~/era_market): bash src/eval_extra/pivot_ace_v24_cover05.sh <gpu>
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; R=$PWD; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
E=neutral,1960s,1970s,1980s,1990s,2000s,2010s
for arm in s0 s1 static; do case $arm in static) ad=static_s0; dose=1.0;; *) ad=dose5p0_$arm; dose=5.0;; esac
  o=pivot_ace_cover05_${arm}_V24
  (cd ext/ACE-Step-1.5 && ADAPTER_DS=V GENDIR=$R/$o ERAS=$E $R/venv_ace/bin/python -u $R/src/315_heldout_v24.py gen --adapter ace_era_adapter_on_lora_aug_e24_$ad --dose $dose --lora $PWD/ace_lora_out_aug_e3/final --scale 1.0 --strength 0.5 --outdir $R/$o --seeds 0 1) > logs/$o.log 2>&1 || { echo FAIL gen $o; continue; }
  ERAS=$E GENDIR=$o venv/bin/python src/315_heldout_v24.py probe --out results/${o}_eval.json --train_cond acccodec_norm --seeds 0 1 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json > logs/${o}_eval.log 2>&1 || echo FAIL eval $o
  PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py $o > logs/${o}_score.log 2>&1 || echo FAIL score $o
done
echo COVER05_DONE
