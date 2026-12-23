#!/bin/bash
# Era LoRA trained on the loudness/bandwidth-randomised accompaniment stems (232), recipe of 136_ace_lora.sh (rank 64, alpha 128, 3 epochs), then generation and read-out like 137. usage: bash src/233_ace_lora_aug.sh <gpu> [training seed]   (from ~/era_market)
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; sd=${2:-}; SEEDARG=""; SUF=""; [ -n "$sd" ] && SEEDARG="--seed $sd" && SUF="_s$sd"; export CUDA_VISIBLE_DEVICES=$g
[ -d ace_lora/data_aug ] || ./venv/bin/python src/232_ace_lora_data_aug.py
cd ext/ACE-Step-1.5; R=$PWD; PY=${ERA_MARKET_ROOT:-$HOME/era_market}/venv_ace/bin/python; W=${ERA_MARKET_ROOT:-$HOME/era_market}/src/136_run_trainer.py
[ "$(ls $R/ace_lora_tensors_aug 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ${ERA_MARKET_ROOT:-$HOME/era_market}/ace_lora/data_aug --tensor-output $R/ace_lora_tensors_aug --checkpoint-dir ./checkpoints --model-variant turbo --max-duration 30 --device cuda:0 > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/ace_lora_pre_aug.log 2>&1
$PY $W --dataset-dir $R/ace_lora_tensors_aug --output-dir $R/ace_lora_out_aug_e3$SUF --checkpoint-dir ./checkpoints --model-variant turbo --adapter-type lora --rank 64 --alpha 128 --batch-size 4 --gradient-accumulation 1 --epochs 3 --save-every 1 --lr 1e-4 --device cuda:0 $SEEDARG --yes --plain > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/ace_lora_train_aug_e3$SUF.log 2>&1
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; bash src/137_ace_lora_eval.sh $g ace_lora_gen_aug_e3$SUF ace_lora_out_aug_e3$SUF/final 0.5 1.0
