# Changes relative to the original project

All files under `src/` are byte-identical to the original project (`topic1_decade_market/` of the research repository, git HEAD at the time of the clean-up) except for the items below.
Model code, hyper-parameters and evaluation code were not changed.

## 1. Edited lines (36 lines in 20 files): hard-coded working directory

The original scripts assume the working directory `~/era_market` of the server. Every executed occurrence now reads the environment variable `ERA_MARKET_ROOT` first and falls back to the original value, so with the variable unset the behaviour is exactly the original one.
Python: `os.path.expanduser("~/era_market...")` becomes `os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "...")`. Shell: `~/era_market` becomes `${ERA_MARKET_ROOT:-$HOME/era_market}`.
In `src/316_heldout_v24.sh` the first `cd` pointed at an absolute working directory of the original user (shown below as `/home/<user>/era_market`); it now uses the same `ERA_MARKET_ROOT` fallback.
Docstrings and comments that still say `~/era_market` were left untouched. Several scripts patch other scripts in memory by exact text match; it was checked that none of the strings they search for (38 literals) changes its number of occurrences because of these edits.

### `src/04_probe.py` (1 line)

```diff
@@ -13 +13 @@
-ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True); ap.add_argument("--emb", default=os.path.expanduser("~/era_market/emb"))
+ap = argparse.ArgumentParser(); ap.add_argument("--ds", required=True); ap.add_argument("--emb", default=os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/emb"))
```

### `src/137_ace_lora_eval.sh` (2 lines)

```diff
@@ -3 +3 @@
-cd ~/era_market; g=$1; o=$2; l=$3; st=${4:-0.5}; sc=${5:-1.0}; export CUDA_VISIBLE_DEVICES=$g
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; o=$2; l=$3; st=${4:-0.5}; sc=${5:-1.0}; export CUDA_VISIBLE_DEVICES=$g
@@ -5 +5 @@
-(cd ext/ACE-Step-1.5; ~/era_market/venv_ace/bin/python ~/era_market/src/137_ace_lora_gen.py $LA --strength $st --outdir $o --seeds 0 1 > ~/era_market/logs/$o.log 2>&1)
+(cd ext/ACE-Step-1.5; ${ERA_MARKET_ROOT:-$HOME/era_market}/venv_ace/bin/python ${ERA_MARKET_ROOT:-$HOME/era_market}/src/137_ace_lora_gen.py $LA --strength $st --outdir $o --seeds 0 1 > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/$o.log 2>&1)
```

### `src/137_ace_lora_gen.py` (3 lines)

```diff
@@ -5 +5 @@
-sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser("~/era_market/src"))
+sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/src"))
@@ -12 +12 @@
-QC = __import__("json").load(open(os.path.expanduser("~/era_market/results/qwen_captions_A.json"))) if os.environ.get("PERSONG_QCAP") else {}
+QC = __import__("json").load(open(os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/results/qwen_captions_A.json"))) if os.environ.get("PERSONG_QCAP") else {}
@@ -14 +14 @@
-H = os.path.expanduser("~/era_market"); SR = 24000
+H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); SR = 24000
```

### `src/166_fetch_pair_audio.py` (2 lines)

```diff
@@ -9,2 +9,2 @@
-FF = os.environ.get("FFMPEG", os.path.expanduser("~/era_market/bin/ffmpeg"))
-YT = os.environ.get("YTDLP", os.path.expanduser("~/era_market/venv/bin/yt-dlp"))
+FF = os.environ.get("FFMPEG", os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/bin/ffmpeg"))
+YT = os.environ.get("YTDLP", os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/venv/bin/yt-dlp"))
```

### `src/211_stemfx_baseline.py` (1 line)

```diff
@@ -11 +11 @@
-H = os.path.expanduser("~/era_market"); SR = 24000; AD = f"{H}/data/ex/dataset_A"
+H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); SR = 24000; AD = f"{H}/data/ex/dataset_A"
```

### `src/215_stemfx_pipeline.sh` (1 line)

```diff
@@ -4 +4 @@
-cd ~/era_market; g=$1; o=$2; m=$3; k=${4:-10}; a=${5:-2}; export CUDA_VISIBLE_DEVICES=$g
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; o=$2; m=$3; k=${4:-10}; a=${5:-2}; export CUDA_VISIBLE_DEVICES=$g
```

### `src/220_era_adapter_train.py` (1 line)

```diff
@@ -4 +4 @@
-sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser("~/era_market/src"))
+sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/src"))
```

### `src/221_era_adapter_gen.py` (3 lines)

```diff
@@ -5 +5 @@
-sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser("~/era_market/src"))
+sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/src"))
@@ -13 +13 @@
-H = os.path.expanduser("~/era_market"); SR = 24000
+H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); SR = 24000
@@ -22 +22 @@
-    sys.path.insert(1, os.path.expanduser("~/era_market/src")); from era_adapter import EraAdapter
+    sys.path.insert(1, os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market") + "/src")); from era_adapter import EraAdapter
```

### `src/222_era_adapter.sh` (7 lines)

```diff
@@ -7 +7 @@
-cd ~/era_market; g=$1; n=$2; m=$3; ep=${4:-6}; lr=${5:-5e-4}; sd=${6:-0}; ds=${7:-1.0}; export CUDA_VISIBLE_DEVICES=$g
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; n=$2; m=$3; ep=${4:-6}; lr=${5:-5e-4}; sd=${6:-0}; ds=${7:-1.0}; export CUDA_VISIBLE_DEVICES=$g
@@ -12 +12 @@
-R=os.path.expanduser("~/era_market"); D=R+"/ace_lora/data_neutral"
+R=os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market")); D=R+"/ace_lora/data_neutral"
@@ -21,5 +21,5 @@
-cd ext/ACE-Step-1.5; R=$PWD; PY=~/era_market/venv_ace/bin/python; W=~/era_market/src/136_run_trainer.py
-[ "$(ls $R/ace_lora_tensors_neutral 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ~/era_market/$D --tensor-output $R/ace_lora_tensors_neutral --checkpoint-dir ./checkpoints --model-variant turbo --max-duration 30 --device cuda:0 > ~/er...
-$PY ~/era_market/src/220_era_adapter_train.py --tensors ace_lora_tensors_neutral --out ace_era_adapter_$n --mode $m --epochs $ep --lr $lr --seed $sd --site $SITE --zdrop ${ERA_ZDROP:-0} $LA > ~/era_market/logs/era_adapter_train_$n.log 2>&1
-o=ace_era_gen_$n; $PY ~/era_market/src/221_era_adapter_gen.py --adapter ace_era_adapter_$n --dose $ds $LG --strength 0.5 --outdir $o --seeds 0 1 > ~/era_market/logs/$o.log 2>&1
-cd ~/era_market
+cd ext/ACE-Step-1.5; R=$PWD; PY=${ERA_MARKET_ROOT:-$HOME/era_market}/venv_ace/bin/python; W=${ERA_MARKET_ROOT:-$HOME/era_market}/src/136_run_trainer.py
+[ "$(ls $R/ace_lora_tensors_neutral 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ${ERA_MARKET_ROOT:-$HOME/era_market}/$D --tensor-output $R/ace_lora_tensors_neutral --checkpoint-dir ./checkpoints --model-variant turbo --max-duration 3...
+$PY ${ERA_MARKET_ROOT:-$HOME/era_market}/src/220_era_adapter_train.py --tensors ace_lora_tensors_neutral --out ace_era_adapter_$n --mode $m --epochs $ep --lr $lr --seed $sd --site $SITE --zdrop ${ERA_ZDROP:-0} $LA > ${ERA_MARKET_ROOT:-$HOME/era_market}/log...
+o=ace_era_gen_$n; $PY ${ERA_MARKET_ROOT:-$HOME/era_market}/src/221_era_adapter_gen.py --adapter ace_era_adapter_$n --dose $ds $LG --strength 0.5 --outdir $o --seeds 0 1 > ${ERA_MARKET_ROOT:-$HOME/era_market}/logs/$o.log 2>&1
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}
```

### `src/233_ace_lora_aug.sh` (5 lines)

```diff
@@ -3 +3 @@
-cd ~/era_market; g=$1; sd=${2:-}; SEEDARG=""; SUF=""; [ -n "$sd" ] && SEEDARG="--seed $sd" && SUF="_s$sd"; export CUDA_VISIBLE_DEVICES=$g
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; g=$1; sd=${2:-}; SEEDARG=""; SUF=""; [ -n "$sd" ] && SEEDARG="--seed $sd" && SUF="_s$sd"; export CUDA_VISIBLE_DEVICES=$g
@@ -5,4 +5,4 @@
-cd ext/ACE-Step-1.5; R=$PWD; PY=~/era_market/venv_ace/bin/python; W=~/era_market/src/136_run_trainer.py
-[ "$(ls $R/ace_lora_tensors_aug 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ~/era_market/ace_lora/data_aug --tensor-output $R/ace_lora_tensors_aug --checkpoint-dir ./checkpoints --model-variant turbo --max-duration 30 --device cuda:0...
-$PY $W --dataset-dir $R/ace_lora_tensors_aug --output-dir $R/ace_lora_out_aug_e3$SUF --checkpoint-dir ./checkpoints --model-variant turbo --adapter-type lora --rank 64 --alpha 128 --batch-size 4 --gradient-accumulation 1 --epochs 3 --save-every 1 --lr 1e-4...
-cd ~/era_market; bash src/137_ace_lora_eval.sh $g ace_lora_gen_aug_e3$SUF ace_lora_out_aug_e3$SUF/final 0.5 1.0
+cd ext/ACE-Step-1.5; R=$PWD; PY=${ERA_MARKET_ROOT:-$HOME/era_market}/venv_ace/bin/python; W=${ERA_MARKET_ROOT:-$HOME/era_market}/src/136_run_trainer.py
+[ "$(ls $R/ace_lora_tensors_aug 2>/dev/null | wc -l)" -gt 100 ] || $PY $W --preprocess --audio-dir ${ERA_MARKET_ROOT:-$HOME/era_market}/ace_lora/data_aug --tensor-output $R/ace_lora_tensors_aug --checkpoint-dir ./checkpoints --model-variant turbo --max-dur...
+$PY $W --dataset-dir $R/ace_lora_tensors_aug --output-dir $R/ace_lora_out_aug_e3$SUF --checkpoint-dir ./checkpoints --model-variant turbo --adapter-type lora --rank 64 --alpha 128 --batch-size 4 --gradient-accumulation 1 --epochs 3 --save-every 1 --lr 1e-4...
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; bash src/137_ace_lora_eval.sh $g ace_lora_gen_aug_e3$SUF ace_lora_out_aug_e3$SUF/final 0.5 1.0
```

### `src/316_heldout_v24.sh` (1 line)

```diff
@@ -3 +3 @@
-cd /home/<user>/era_market
+cd "${ERA_MARKET_ROOT:-$HOME/era_market}"
```

### `src/common.py` (1 line)

```diff
@@ -2 +2 @@
-ROOT = os.path.expanduser("~/era_market")
+ROOT = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market"))
```

### `src/eval_extra/pivot_ace_gen.py` (1 line)

```diff
@@ -6 +6 @@
-H = os.path.expanduser("~/era_market")
+H = os.path.expanduser(os.environ.get("ERA_MARKET_ROOT", "~/era_market"))
```

### `src/eval_extra/pivot_ace_sweep.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; shift
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; shift
```

### `src/eval_extra/pivot_ace_v24.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

### `src/eval_extra/pivot_ace_v24_cover05.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; R=$PWD; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; R=$PWD; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
```

### `src/eval_extra/pivot_eval.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
```

### `src/eval_extra/pivot_run.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6; shift
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6; shift
```

### `src/eval_extra/pivot_shuf.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1; s=$2
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1; s=$2
```

### `src/run_codec.sh` (1 line)

```diff
@@ -3 +3 @@
-cd ~/era_market; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
+cd ${ERA_MARKET_ROOT:-$HOME/era_market}; export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
```

## 2. Provenance of the files that were not simply copied

| File | Note |
|---|---|
| `src/build_pair_manifest.py` | Copied from `team_discussion/build_pair_manifest.py` of the original project (moved into `src/`); unchanged. |
| `src/eval_extra/pivot_run.sh` | Not in the original git repository. Recreated from the file on the old server (470 bytes, sha256 `05a55a97eefdf166f2b62c166eaa4a518502ef958823a1d45629d83c82cc900c` before the edit shown above, verified against the text printed from the server). Only line 3 differs (`ERA_MARKET_ROOT`). |
| `src/316_heldout_v24.sh` | Copied from the original project; driver of the frozen V24 runs (`heldout_V24_{s0,s1,static}`). Only the first `cd` line was edited (see section 1). |
| `src/166_fetch_pair_audio.py` | Copied from git HEAD. The copy on the old server (mtime 2026-11-25) is an earlier edit without the line that shuffles the pair order before fetching; the set of URLs tried is the same, only the order of the requests differs. |
| `src/176_alt_youtube_candidates.py` | Not copied: it belongs to an earlier iteration (alternative YouTube videos for the 60-per-cell manifest) and is not part of the pipeline described in the report. |

## 3. Known stale text inside unchanged files

* `src/100_songecho_sao.py` still says "Status: written, NOT run" in its docstring; the SongEcho rows of Table 1 were produced with it through `src/eval_extra/pivot_night.py`.
* `src/98_era_axis_lora.py` has an unused `--pdrop` option (only `--zdrop`, default 0.1, acts).
* Several docstrings use the code names `A` (MAIL) and `V` (Discogs-VI-Sub).
