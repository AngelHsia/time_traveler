#!/bin/bash
# Era adapter experiment: neutral-caption tensors (once), adapter training (mode era|static), generation (dose 1.0) and read-out.
# usage (from ~/era_market): bash src/222_era_adapter.sh <gpu> <name> <mode era|static> [epochs=6] [lr=5e-4] [seed=0] [dose=1.0]
# env ERA_ZDROP=<p>: era-condition dropout probability during adapter training (default 0)
# env ERA_SITE=mlp|cross|both (where the modulation acts; default mlp)
# env ERA_LORA=<LoRA final dir>: adapter trained on the decoder with that LoRA merged, and generation with the LoRA (scale 1) loaded plus the adapter
cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; n=$2; m=$3; ep=${4:-6}; lr=${5:-5e-4}; sd=${6:-0}; ds=${7:-1.0}; export CUDA_VISIBLE_DEVICES=$g
D=ace_lora/data_neutral
SITE=${ERA_SITE:-mlp}; LA=""; LG=""; [ -n "$ERA_LORA" ] && LA="--lora $ERA_LORA" && LG="--lora $ERA_LORA --scale 1.0"
if [ ! -d $D ]; then mkdir -p $D; ./venv/bin/python - <<'P'
import json,os
R=os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); D=R+"/ace_lora/data_neutral"
import sys; sys.path.insert(0,R+"/src"); import prompts_era
for f in os.listdir(R+"/ace_lora/data"):
    b,e=os.path.splitext(f)
    if e==".wav" or f.endswith(".lyrics.txt"): os.symlink(R+"/ace_lora/data/"+f, D+"/"+f)
    elif e==".json":
        d=json.load(open(R+"/ace_lora/data/"+f)); d["caption"]=prompts_era.ERAS["neutral"]; json.dump(d,open(D+"/"+f,"w"))
P
fi
cd ext/ACE-Step-1.5; R=$PWD; PY=${ERA_MARKET_ROOT:-$HOME/era_market}/venv_ace/bin/python; W=${ERA_MARKET_ROOT:-$HOME/era_market}/src/136_run_trainer.py
[ "$(ls $R/ace_lora_tensors_neutral 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ${ERA_MARKET_ROOT:-$HOME/era_market}/$D --tensor-output $R/ace_lora_tensors_neutral --checkpoint-dir ./checkpoints --model-variant turbo --max-duration 30 --device cuda:0 > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/ace_lora_pre_neutral.log 2>&1
$PY ${ERA_MARKET_ROOT:-$HOME/era_market}/src/220_era_adapter_train.py --tensors ace_lora_tensors_neutral --out ace_era_adapter_$n --mode $m --epochs $ep --lr $lr --seed $sd --site $SITE --zdrop ${ERA_ZDROP:-0} $LA > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/era_adapter_train_$n.log 2>&1
o=ace_era_gen_$n; $PY ${ERA_MARKET_ROOT:-$HOME/era_market}/src/221_era_adapter_gen.py --adapter ace_era_adapter_$n --dose $ds $LG --strength 0.5 --outdir $o --seeds 0 1 > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/$o.log 2>&1
cd ${ERA_MARKET_ROOT:-$HOME/era_market}
ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=$o ./venv/bin/python src/10_eval_gen.py --out results/${o}_eval.json --train_cond acccodec_norm --seeds 0 1 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json > logs/${o}_eval.log 2>&1
OUT_PREFIX=results/six_decades_$o ./venv/bin/python src/78_six_decades.py $o=results/${o}_eval.json > logs/${o}_six.log 2>&1
touch $o.done
