#!/bin/bash
# StemFX production-only baseline: generation + era read-out + six-decade table for one setting (identity scores are run afterwards, once, for all sets: 202_clews_identity.py, 54_vinet_identity.py write one shared json).
# usage (from ~/era_market): bash src/215_stemfx_pipeline.sh <gpu> <set name> <mode proto|contrast|nn> [k=10] [alpha=2]
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; o=$2; m=$3; k=${4:-10}; a=${5:-2}; export CUDA_VISIBLE_DEVICES=$g
venv_stemfx/bin/python src/211_stemfx_baseline.py --outdir $o --mode $m --k $k --alpha $a > logs/$o.log 2>&1
ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=$o ./venv/bin/python src/10_eval_gen.py --out results/${o}_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json > logs/${o}_eval.log 2>&1
OUT_PREFIX=results/six_decades_$o ./venv/bin/python src/78_six_decades.py $o=results/${o}_eval.json > logs/${o}_six.log 2>&1
touch $o.eval.done
