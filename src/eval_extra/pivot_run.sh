#!/bin/bash
# MusicGen pivot runs, one GPU. usage (from ~/era_market): bash src/eval_extra/pivot_run.sh <gpu> <ds:chroma:seed>...
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6; shift
for j in "$@"; do IFS=: read ds ch s <<< "$j"; n=ax_onehot_pfx16; [ $s != 0 ] && n=${n}_s$s; o=pivot_mg_${ds}_${ch}_s$s
  venv/bin/python -u src/eval_extra/pivot_musicgen_gen.py $ds $ch $n $o > logs/$o.log 2>&1 && touch $o.done || echo FAIL $o
done
