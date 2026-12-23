# Time-Traveler: Shifting Cover Songs Across Eras

Code and stored results for the paper *Time-Traveler: Shifting Cover Songs Across Eras*: era-conditioned cover-song generation (ACE-Step 1.5 and MusicGen-Melody adapters), the era probes used to measure the shift (Era Gap), and the CLEWS-based content-preservation metric.

This repository is a cleaned-up extract of the research code. It contains the scripts behind the tables and figures of the paper, the stored aggregate results that rebuild Table 1 and Figure 3, and notes on everything that has to be obtained elsewhere. It does **not** contain audio, datasets, model checkpoints, generated audio or logs.

## What was verified, and what was not

The clean-up (2026-12-22) was tested in a fresh clone with a new Python 3.11.14 environment (NVIDIA RTX A6000, driver 550, torch 2.5.1+cu124). Only what is listed as verified was actually run. Everything else is the code and the command as used for the paper, but it was **not re-run** during the clean-up, so it is not claimed to reproduce.

| Item | Status | What was run |
|---|---|---|
| Table 1 and Figure 3 from the stored results (`src/eval_extra/pivot_report.py`) | verified | regenerates `results/eval_extra/pivot_report.{md,png}` byte-identical to the stored files, CPU only |
| Hard-coded path edits | verified | `CHANGES.md`; with `ERA_MARKET_ROOT` unset the scripts resolve the same paths as the originals |
| MAIL data preparation, `A24` list, one-hot era code | verified | `scripts/prepare_data_from_pack.py`, `scripts/make_a24_list.py` (same 24 clips in the same order as the stored results), `scripts/make_onehot_z.py` (byte-identical to the file used for the paper) |
| Full MAIL chain (`01_separate.py`, `02_embed.py`, `02b_embed_muq.py`, `run_codec.sh`, all 1,290 clips) regenerated into a new directory | verified, **layer and C identical, accuracies close** | the CV selects MERT layer 22 / MuQ layer 9 with C = 0.01 for the EnCodec round-trip condition, as in the stored `probe_codec_*_A.json`; the 5-fold CV accuracy / validation accuracy differ by about 1 point (MERT 0.455 / 0.439 vs 0.466 / 0.462 stored; MuQ 0.425 / 0.424 vs 0.435 / 0.432), i.e. not bit-identical (new environment, GPU, fp16) |
| Preprocessing and MAIL probes on a 60-clip subset (Demucs, EnCodec round trip, MERT / MuQ embeddings, `04_probe.py`) | verified (plumbing only) | `src/01_separate.py`, `02_embed.py`, `02b_embed_muq.py`, `run_codec.sh` unchanged; accuracies on 12 validation clips are meaningless |
| V-probe on the Discogs-VI-Sub originals: features (Demucs, EnCodec round trip, MERT / MuQ) of the 2,373 originals, taken from the authors' data pack, `310_independent_probe.py`, `scripts/fig2_probe_confusion.py` | verified, **close to but not identical to the paper** | validation accuracy 0.498 (MERT L22) / 0.529 (MuQ L9) vs 0.506 / 0.523 in the paper; within +-1 decade 84.5 / 82.0 % (paper 84.3 / 82.0), MAE 0.74 / 0.75 (0.74 / 0.76); per-decade recall of the six decades 78 / 43 / 45 / 39 / 22 / 13 % (MERT) and 78 / 56 / 50 / 31 / 20 / 13 % (MuQ), paper 78 / 43 / 50 / 37 / 22 / 13 and 79 / 53 / 46 / 34 / 22 / 9. The probe was trained on the same 1,889 originals and tested on the same 484, with the layers and C of the paper; the small differences are expected from a new environment, GPU and fp16 embeddings and have not been traced further |
| Generation with the base MusicGen-Melody (no adapter; `07_generate.py`, 6 clips, 3 prompts) and the era read-out of the generated audio (`10_eval_gen.py`) | verified (plumbing only) | both scripts ran to completion and wrote 42 rows (identity, EnCodec round trip, two DSP baselines, three prompts); the probe is the 60-clip smoke probe, so the numbers say nothing |
| HPCP chroma (`143_hpcp_chroma.py`, `venv_ess` with the pins of `requirements/essentia.txt`) | verified (plumbing only) | 60 clips, output shape (235, 12), rows sum to 1 |
| CLEWS checkpoint download (`scripts/setup_external.sh clews`) | verified | 2,372,927,734 bytes, sha256 `227eb14c...` as pinned in `THIRD_PARTY.md`; took over an hour on this connection |
| CLEWS + chroma content scoring (`src/eval_extra/pivot_score.py`) on the 6-clip MusicGen set made above | verified (plumbing only) | checkpoint loads ("All keys matched"), scores and `results/eval_extra/pivot_content/<set>.json` are written; the gallery has only 6 songs, so the numbers say nothing |
| Training of any adapter or LoRA, generation with the adapters, CLEWS scoring of the paper's generated sets (`clews_content.py`, `pivot_leakage.py`), `pivot_table.py` / `tradeoff_fig.py` re-runs, ACE-Step, SongEcho, MuseControlLite and StemFX environments and scripts | **not verified** | not run in the clean-up (no training was started; the trained adapters of the paper are not part of this repository) |

Two sources of non-reproducibility are known and also stated in the paper: the ACE-Step sweep points of Figure 3 and the V24 star were generated without fixed decoding seeds, and the YouTube audio of Discogs-VI-Sub changes over time (the paper's final retrieval pass was on 2026-11-26).

## Names in the paper and in the code

| Paper | Code |
|---|---|
| MAIL dataset | dataset `A` (`data/ex/dataset_A`, `A_*` files) |
| Discogs-VI-Sub | dataset `V` (`data/ex/dataset_V`, `V_*` files) |
| A24, V24 | first 4 validation clips per decade of `A` (`gen/picked.txt`); 4 validation originals per decade of `V` (`results/heldout_V24_clips.txt`) |
| V-probe (MERT-v2 layer 22, MuQ layer 9, C from the MAIL probe CV) | `src/310_independent_probe.py`; layer / C come from `results/probe_codec_{mert,muq}_A.json` (written by `src/run_codec.sh`) |
| MusicGen era adapter | `ax_onehot_pfx16` (seeds `_s1`, `_s2`) |
| Shuffled-label control | `ax_shuf_pfx16_s{0,1,2}` |
| LEACE-z adapter | `ax_ctrlc_pfx16` (seeds `_s1`, `_s2`), z = `A_eraz_mert_leacec0.0_s0` |
| ACE-Step era adapter / static control | `ace_era_adapter_on_lora_aug_e24_dose5p0_s{0..3}` / `..._static_s0` |
| Era LoRA of ACE-Step | `ace_lora_out_aug_e3` |

## Layout

```
src/                 scripts of the paper (original names; several scripts patch each other by exact text, do not rename)
src/eval_extra/      generation drivers, scoring, Table 1 / Figure 3
scripts/             helpers added in this repository (no model code): data preparation, one-hot code, A24 list, Figure 2, external setup
results/             stored aggregate results (probe settings, V24 freeze, evaluation rows behind Table 1 and Figure 3)
requirements/        package pins per environment
CHANGES.md           every difference from the original scripts
THIRD_PARTY.md       external code, models and data with pinned revisions and licenses
```

The scripts expect a working directory with the layout of the original server. **The repository root is that working directory**: `export ERA_MARKET_ROOT=$PWD` in the clone (default of the scripts if unset: `~/era_market`). Data, embeddings, stems, generated audio, logs and the virtual environments `venv`, `venv_ace`, `venv_mcl`, `venv_stemfx`, `venv_ess` are created inside it and are git-ignored; the scripts call `venv/bin/python` etc. relative to it.

## Setup

```bash
git clone https://github.com/AngelHsia/time_traveler.git && cd time_traveler
export ERA_MARKET_ROOT=$PWD

# main environment (tested)
uv venv --python 3.11 venv
uv pip install --python venv/bin/python --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1
uv pip install --python venv/bin/python -r requirements/main.txt

# external code at the pinned revisions, CLEWS python libraries and checkpoint (2.4 GB, read from the Zenodo archive with range requests)
bash scripts/setup_external.sh code pylibs clews
```

Model weights are downloaded from the Hugging Face Hub on first use (revisions in `THIRD_PARTY.md`). `stabilityai/stable-audio-open-1.0` (needed by SongEcho and MuseControlLite) is gated: accept its terms and run `huggingface-cli login`. Other environments (`requirements/{ace,mcl,stemfx,essentia}.txt`) are only needed for the corresponding scripts; ACE-Step, mcl and stemfx pins are the ones recorded for the paper and were not re-installed here; the Essentia environment is tested below. CUDA 12.4 wheels do not run on Blackwell GPUs; use CUDA 12.8 wheels (torch >= 2.7) there (not tested).

## Data

* **MAIL (`A`)** is course data and cannot be redistributed. Ask the authors for the data pack (`manifest_A.csv`, `audio/audio_A.tar`; 1,290 clips of 30 s at 24 kHz mono, 1,026 / 132 / 132 train / validation / test, 1,158 labelled). Then `python scripts/prepare_data_from_pack.py --pack <data_pack> --ds A` creates `data/ex/dataset_A/` (audio and `manifest.csv`).
* **Discogs-VI-Sub (`V`)** is built from the Discogs-VI-YT metadata (Zenodo 13983028, `main.zip`, member `main/Discogs-VI-YT-20240701.jsonl`, CC BY-NC-SA 4.0). The audio is fetched from YouTube by the user and is not redistributed:
  ```bash
  mkdir -p dvi_pairs
  python src/build_pair_manifest.py <Discogs-VI-YT-20240701.jsonl> dvi_pairs/pairs_sample.csv 150 0   # 150 pairs per decade cell, seed 0
  python src/166_fetch_pair_audio.py dvi_pairs/pairs_sample.csv dvi_pairs 12                           # needs ffmpeg (FFMPEG=...) and yt-dlp; repeat to retry failed versions
  python src/167_prep_pairs.py $ERA_MARKET_ROOT/dvi_pairs                                              # 24 kHz mono wavs + clique-level 80/20 split -> data/ex/dataset_V
  ```
  The manifest produced by the first command was checked byte for byte against the one used for the paper (`sha256 35228dcffaaaaa0eef4ebdf4be7d65c3d2205fff7bd5f3e9f9717d35c453b411`, 3,150 pairs). The paper's retrieval (5,465 of 6,300 versions on 2026-11-26, 2,373 complete pairs, 1,889 / 484 train / validation cliques) cannot be repeated exactly later because videos disappear; the authors can share the clips of that pass as a data pack, from which `python scripts/prepare_data_from_pack.py --pack <data_pack> --ds V` rebuilds `data/ex/dataset_V/` (add `--orig-only` for the V-probe, which uses originals only).
* `python scripts/make_a24_list.py` writes `gen/picked.txt` (A24). V24 is fixed by `results/heldout_V24_clips.txt` (checked by `results/heldout_V24_freeze.sha256`).
* `python scripts/make_onehot_z.py` writes `emb/A_eraz_onehot_s0.npy`, the 6-d decade code that the MusicGen adapter is conditioned on.

## Reproducing the paper

Run everything from the repository root with `ERA_MARKET_ROOT` set. `<gpu>` is a GPU index. Commands marked (not re-run) are the commands used for the paper.

### Table 1 and Figure 3 from the stored results (verified)

```bash
venv/bin/python src/eval_extra/pivot_report.py      # -> results/eval_extra/pivot_report.{md,png}: Table 1 (both parts) and Figure 3
```

It reads `results/eval_extra/{pivot_table.json,tradeoff_clews.json,clews_content.json,pivot_content/*.json}`. Those files are the outputs of the evaluation chain below (`pivot_table.py`, `tradeoff_fig.py`, `clews_content.py` and `pivot_score.py`), which needs the generated audio and the per-clip embedding files (`results/*_eval.json`, `results/*_eval_emb.npz`; not included in this version of the repository).

### Era probes (Sections 2.2, 2.3, 3.1)

```bash
venv/bin/python src/01_separate.py --ds A                                   # Demucs htdemucs, 24 kHz mono vocal / accompaniment stems
venv/bin/python src/02_embed.py --ds A --conds acc_norm                     # -23 LUFS, MERT-v2-30s layer-wise mean-pooled embeddings
venv/bin/python src/02b_embed_muq.py --ds A --conds acc_norm                # MuQ
bash src/run_codec.sh <gpu>      # EnCodec 32 kHz 2.2 kbps round trip -> embeddings -> probes with layer / C chosen by 5-fold CV on the MAIL training split
                                 #   -> results/probe_codec_mert_A.json, results/probe_codec_muq_A.json
```

Discogs-VI-Sub probe (the V-probe of the paper; features for the training and validation originals):

```bash
venv/bin/python src/01_separate.py --ds V
venv/bin/python src/12_codec_resynth.py --ds V
venv/bin/python src/02_embed.py --ds V --conds acccodec_norm
venv/bin/python src/02b_embed_muq.py --ds V --conds acccodec_norm
venv/bin/python src/310_independent_probe.py        # prints the V-probe validation accuracy (MERT layer 22, MuQ layer 9)
venv/bin/python scripts/fig2_probe_confusion.py     # Figure 2 and the statistics of Section 3.1 -> results/fig2_probe_confusion.{png,json}
```

The V-probe layers (22, 9) are set in `src/310_independent_probe.py`; C is read from the MAIL probe files above.

### ACE-Step 1.5 (not re-run)

```bash
venv/bin/python src/136_ace_lora_data.py && venv/bin/python src/232_ace_lora_data_aug.py      # era LoRA training data (loudness / bandwidth augmented stems)
bash src/233_ace_lora_aug.sh <gpu>                                                           # era LoRA: rank 64, alpha 128, 3 epochs  -> ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
L=$ERA_MARKET_ROOT/ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
for s in 0 1 2 3; do ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_dose5p0_s$s era 24 5e-4 $s 5.0; done   # era adapter, 24 epochs, lr 5e-4
ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_static_s0 static 24 5e-4 0 1.0                              # static control
```

Inference settings of Table 1 / Figure 3 (cover 0.5, cover-nofsq 1.0, cover 1.0 with `cover_noise_strength` 0.1 / 0.15 / 0.25 / 0.5, dose sweeps) are selected by the first argument of `src/eval_extra/pivot_ace_gen.py <setting> <s0|s1|s2|s3|static>`; rows with a fixed decoding seed set `PIVOT_FIXSEED=1`, V24 rows `PIVOT_DS=V`. The drivers are `src/eval_extra/pivot_night.py <gpu>` (`NIGHT=2` for seeds 2 and 3), `pivot_ace_sweep.sh`, `pivot_ace_v24.sh`, `pivot_ace_v24_cover05.sh`, and `316_heldout_v24.sh {s0,s1,static}` for the frozen V24 runs.

### MusicGen-Melody adapter and controls (not re-run)

```bash
venv/bin/python scripts/make_onehot_z.py
# adapter: LoRA r16 / alpha 32 on q, k, v, out_proj + zero-initialised linear map of the standardised one-hot code on 16 sentinel tokens
venv/bin/python src/98_era_axis_lora.py --z A_eraz_onehot_s0 --name ax_onehot_pfx16 --prefix 16 --seed 0 --steps 3000 --bs 8 --lr 1e-4 --pdrop 0.1
#   seeds 1 and 2: --name ax_onehot_pfx16_s1 --seed 1, --name ax_onehot_pfx16_s2 --seed 2
venv_ess/bin/python src/eval_extra/pivot_hpcp.py                            # HPCP chroma used as the melody condition
bash src/eval_extra/pivot_run.sh <gpu> <ds:chroma:seed> ...   # as run: A:acc:0 A:acc:1 A:acc:2 | V:mix:0 V:mix:1 V:mix:2 A:mix:1 | V:acc:0 V:acc:1 V:acc:2 A:mix:2 (one GPU each)
bash src/eval_extra/pivot_eval.sh <gpu>                                     # probe embeddings, content scores and Table-1 aggregation of these runs
bash src/eval_extra/pivot_shuf.sh <gpu> <0|1|2>                             # shuffled-label control
# LEACE-z control (prerequisite: the three Essentia model files discogs-effnet-bs64-1.pb, genre_discogs400-discogs-effnet-1.pb and .json from https://essentia.upf.edu/models/ in ess_models/;
#   49a_tags_real.py loops over the datasets A and B: B is not part of this release, so it stops with an error after the dataset-A files are written)
# venv_ess/bin/python src/49a_tags_real.py ; venv/bin/python src/03_stats.py --ds A ; CLS=1 venv/bin/python src/97_era_encoder.py mert leace   (-> emb/A_eraz_mert_leacec0.0_s0.npy)
#   seeds 1 and 2 of the adapter are trained by the `pivot_leace_*` jobs of pivot_night.py; seed 0 (`ax_ctrlc_pfx16`) was trained earlier with the same options (its command was not recorded)
```

Guidance sweep and the prompt baselines are jobs of `src/eval_extra/pivot_night.py` (`pivot_guid_*`, `pivot_prompt6_*`). The first MusicGen seed of the A24 full-mix row was generated earlier with `HPCP_CHROMA=1 venv/bin/python src/99b_era_axis_gen.py --name ax_onehot_pfx16 --z A_eraz_onehot_s0 --gm 3 --ge 10 --outdir gen_demo_old_adapter --seeds 0 --eras neutral 1960s 1970s 1980s 1990s 2000s 2010s`.

### Baselines (not re-run)

```bash
bash src/215_stemfx_pipeline.sh <gpu> stemfx_gen proto                      # StemFX
bash src/215_stemfx_pipeline.sh <gpu> stemfx_contrast contrast 10 2         # StemFX contrast
(cd ext/MuseControlLite && ../../venv_mcl/bin/python ../../src/27_musecontrol.py --seeds 0 1)   # MuseControlLite (outputs mcl_gen/)
# SongEcho base / large: jobs `pivot_songecho_*` of src/eval_extra/pivot_night.py (src/100_songecho_sao.py, snapshot 5b01e10b... of the Text-to-Music control family)
venv/bin/python src/07_generate.py --n 24 --eras neutral 1960s 1980s 2010s --seeds 0 1 2   # MusicGen-Melody prompts, 3 decades (set `gen`; the exact original command was not recorded, this one is inferred from pivot_eval.sh)
```

### Evaluation (not re-run, except the probe read-out on the subset)

```bash
# Era probe read-out of a generated set (A24 / V24), then content preservation
ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=<set> venv/bin/python src/10_eval_gen.py --out results/<set>_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json
#   V24 sets: src/315_heldout_v24.py probe ... instead of 10_eval_gen.py
venv/bin/python src/310_independent_probe.py <set>                          # V-probe read-out (results/<set>_indep_eval.json)
PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_score.py <set>          # CLEWS top-1 / distance, chroma scores
PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/clews_content.py --extra_root eval_extra_tmp   # anchors, StemFX, MuseControlLite
PYTHONPATH=src:pylibs_clews:ext/clews venv/bin/python -u src/eval_extra/pivot_leakage.py             # near-duplicate check between MAIL / Discogs-VI-Sub
venv/bin/python src/eval_extra/pivot_table.py && venv/bin/python src/eval_extra/tradeoff_fig.py && venv/bin/python src/eval_extra/pivot_report.py
```

`pivot_table.py` implements the Era Gap of Eq. (1) with the 24-clip bootstrap (50,000 draws, seed 0); `tradeoff_fig.py` and `clews_content.py` produce the CLEWS columns and anchors.

## Known caveats

* Several scripts patch other scripts in memory with exact string matches (`pivot_*`, `315_heldout_v24.py`); the files in `src/` must stay as they are.
* Docstrings still say `~/era_market` and use the code names `A` / `V`; `src/100_songecho_sao.py` still says "NOT run" although its outputs are in Table 1; `--pdrop` of `src/98_era_axis_lora.py` is parsed but unused (`--zdrop`, default 0.1, acts). See `CHANGES.md`.
* The MusicGen adapters of the paper are not provided here; retraining them is the only way to regenerate the MusicGen rows.

## License

Apache-2.0 (see `LICENSE`) for the code in this repository. External code, models and data keep their own licenses (`THIRD_PARTY.md`); the MusicGen-Melody, MERT and MuQ weights are CC-BY-NC-4.0, so results derived from them are for non-commercial use.
