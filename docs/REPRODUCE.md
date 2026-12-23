# Full command list

Run from the repository root with `ERA_MARKET_ROOT` set (see the README); `<gpu>` is a GPU index. Commands marked † were reconstructed from the project notes and scripts, they were not recorded as typed. For what was tested, see [`VERIFICATION.md`](VERIFICATION.md).

## Era probes (Sections 2.2, 2.3 and 3.1 of the report)

```bash
venv/bin/python src/01_separate.py --ds A                          # Demucs: 24 kHz mono vocal / accompaniment stems
venv/bin/python src/02_embed.py --ds A --conds acc_norm            # MERT-v2-30s layer-wise embeddings
venv/bin/python src/02b_embed_muq.py --ds A --conds acc_norm       # MuQ
bash src/run_codec.sh <gpu>      # EnCodec round trip, embeddings, probes (layer and C by 5-fold CV) -> results/probe_codec_{mert,muq}_A.json
# V-probe: Discogs-VI-Sub originals, MERT layer 22 / MuQ layer 9, C from the MAIL probe
venv/bin/python src/01_separate.py --ds V && venv/bin/python src/12_codec_resynth.py --ds V
venv/bin/python src/02_embed.py --ds V --conds acccodec_norm && venv/bin/python src/02b_embed_muq.py --ds V --conds acccodec_norm
venv/bin/python src/310_independent_probe.py                       # V-probe validation accuracy
venv/bin/python scripts/fig2_probe_confusion.py                    # Figure 2 and the statistics of Section 3.1
```

## ACE-Step inference settings of Table 1 and Figure 3

The settings are selected by `src/eval_extra/pivot_ace_gen.py <setting> <s0|s1|s2|s3|static>` (fixed decoding seed: `PIVOT_FIXSEED=1`; held-out V24 clips: `PIVOT_DS=V`). ACE-Step ignores the seed otherwise. They are driven by `src/eval_extra/pivot_night.py <gpu>` (`NIGHT=2` for seeds 2 and 3), `pivot_ace_sweep.sh`, `pivot_ace_v24.sh`, `pivot_ace_v24_cover05.sh` and `src/316_heldout_v24.sh {s0,s1,static}`.

## MusicGen-Melody controls

```bash
bash src/eval_extra/pivot_run.sh <gpu> <ds:chroma:seed> ...        # † as run: A:acc:0 A:acc:1 A:acc:2 | V:mix:0 V:mix:1 V:mix:2 A:mix:1 | V:acc:0 V:acc:1 V:acc:2 A:mix:2
bash src/eval_extra/pivot_eval.sh <gpu>                            # probe embeddings, content scores, Table 1 aggregation
bash src/eval_extra/pivot_shuf.sh <gpu> <0|1|2>                    # shuffled-label control
# LEACE-z control: needs discogs-effnet-bs64-1.pb and genre_discogs400-discogs-effnet-1.{pb,json} from https://essentia.upf.edu/models/ in ess_models/
venv_ess/bin/python src/49a_tags_real.py                           # loops over datasets A and B; B is not part of this repository, so it stops with an error after the A files are written
venv/bin/python src/03_stats.py --ds A && CLS=1 venv/bin/python src/97_era_encoder.py mert leace    # -> emb/A_eraz_mert_leacec0.0_s0.npy
venv/bin/python src/98_era_axis_lora.py --z A_eraz_mert_leacec0.0_s0 --name ax_ctrlc_pfx16 --prefix 16 --seed 0 --steps 3000 --bs 8 --lr 1e-4 --pdrop 0.1   # †; seeds 1 and 2 are the `pivot_leace_*` jobs of pivot_night.py
```

## Baselines

```bash
bash src/215_stemfx_pipeline.sh <gpu> stemfx_gen proto && bash src/215_stemfx_pipeline.sh <gpu> stemfx_contrast contrast 10 2      # StemFX (venv_stemfx)
(cd ext/MuseControlLite && ../../venv_mcl/bin/python ../../src/27_musecontrol.py --seeds 0 1)                                  # MuseControlLite -> mcl_gen/
# SongEcho base / large: the `pivot_songecho_*` jobs of src/eval_extra/pivot_night.py (src/100_songecho_sao.py; run bash scripts/setup_external.sh t2m first)
venv/bin/python src/07_generate.py --n 24 --eras neutral 1960s 1980s 2010s --seeds 0 1 2    # † MusicGen-Melody with text prompts
```

MuseControlLite and SongEcho start from `stabilityai/stable-audio-open-1.0`, which needs a Hugging Face login with access to that model.

## Scoring a generated set

```bash
ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=<set> venv/bin/python src/10_eval_gen.py --out results/<set>_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json
#   V24 sets: src/315_heldout_v24.py probe ... instead; V-probe read-out: venv/bin/python src/310_independent_probe.py <set>
export PYTHONPATH=src:pylibs_clews:ext/clews
venv/bin/python -u src/eval_extra/pivot_score.py <set>               # CLEWS top-1 / distance and chroma scores
venv/bin/python -u src/eval_extra/clews_content.py --extra_root eval_extra_tmp   # anchors, StemFX, MuseControlLite
venv/bin/python -u src/eval_extra/pivot_leakage.py                   # near-duplicate check between MAIL and Discogs-VI-Sub
```

## YouTube download

If YouTube answers "Sign in to confirm you're not a bot", `src/166_fetch_pair_audio.py` waits 30 minutes and retries. To pass cookies, point `YTDLP` at a wrapper script that runs `yt-dlp --cookies cookies.txt "$@"` (this was not tested).

## Names in the report and in the code

| Report | Code |
|---|---|
| MAIL / Discogs-VI-Sub | dataset `A` / dataset `V` (`data/ex/dataset_{A,V}`) |
| A24 / V24 | first 4 validation clips per decade of `A` (`gen/picked.txt`) / `results/heldout_V24_clips.txt` |
| MusicGen adapter, shuffled-label control, LEACE-z control | `ax_onehot_pfx16`, `ax_shuf_pfx16_s{0,1,2}`, `ax_ctrlc_pfx16` (seeds `_s1`, `_s2`) |
| ACE-Step era adapter, static control, era LoRA | `ace_era_adapter_on_lora_aug_e24_dose5p0_s{0..3}`, `..._static_s0`, `ace_lora_out_aug_e3` |

Known leftovers of the original project: docstrings still say `~/era_market`; `src/100_songecho_sao.py` says "NOT run" although its outputs are in Table 1; the `--pdrop` option of `98_era_axis_lora.py` is parsed but unused (`--zdrop` acts).
