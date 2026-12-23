# Time-Traveler: Shifting Cover Songs Across Eras

Code and stored results for the paper *Time-Traveler: Shifting Cover Songs Across Eras*: era-conditioned cover-song generation (ACE-Step 1.5 and MusicGen-Melody adapters), the era probes that measure the shift (Era Gap) and the CLEWS content metric.
No audio, datasets, base-model weights, generated audio or logs are in git; the trained adapters of the paper are a separate GitHub Release asset (`scripts/fetch_adapters.sh`, see below). What was actually run during the clean-up, and what was not, is in [VERIFICATION.md](VERIFICATION.md).

## What can be reproduced

| Level | What | Needs | Status |
|---|---|---|---|
| 1 | Table 1 and Figure 3 from the stored aggregates | CPU | verified, byte-identical |
| 2 | Era Gap and CLEWS columns recomputed from per-clip embeddings ("Tier B", 236 MB download) | CPU | verified, byte-identical (from a local copy of the bundle; the release download itself is untested) |
| 3 | Probe read-out and CLEWS scoring of generated audio | generated audio, datasets, CLEWS checkpoint | plumbing verified on a subset |
| 4 | Generation (ACE-Step, MusicGen, baselines) and training | GPU, model weights, datasets | generation ran for ACE-Step, MuseControlLite, SongEcho, StemFX and base MusicGen; training was run only for a few steps / 2-3 epochs on a 48-clip subset (MusicGen adapter, ACE-Step LoRA, era adapter and static control), so the commands are known to run; the paper's adapters were not retrained, they are a Release asset (below) and were checked by generating with the MusicGen headline adapter and the ACE-Step era adapter s0 |

Not bit-reproducible, as stated in the paper: the ACE-Step sweep points of Figure 3 and the V24 star were generated without fixed decoding seeds; the YouTube audio of Discogs-VI-Sub changes over time; embeddings recomputed on other hardware differ slightly (V-probe validation accuracy 0.498 / 0.529 instead of 0.506 / 0.523).

## Setup

```bash
git clone https://github.com/AngelHsia/time_traveler.git && cd time_traveler
export ERA_MARKET_ROOT=$PWD          # the repository root is the working directory of all scripts (default if unset: ~/era_market)
mkdir -p logs                        # the job scripts write their logs here and do not create it

bash scripts/setup_envs.sh main                        # ./venv (needs uv); versions in requirements/main.lock.txt
bash scripts/setup_external.sh code pylibs clews      # ACE-Step, CLEWS, MuseControlLite at pinned commits; CLEWS libraries and checkpoint (2.4 GB)
bash scripts/setup_envs.sh ace                         # optional, separate environments: ace | mcl | stemfx | ess (mcl needs a Hugging Face login with access to stabilityai/stable-audio-open-1.0)
(cd ext/ACE-Step-1.5 && ../../venv_ace/bin/python -m acestep.model_downloader)   # ACE-Step weights (9.4 GB, ext/ACE-Step-1.5/checkpoints); the ACE training scripts do not download them, the generation scripts do on first use
```

CUDA 12.4 wheels do not run on Blackwell GPUs (use torch >= 2.7 with CUDA 12.8, not tested). Model weights come from the Hugging Face Hub on first use (revisions in `THIRD_PARTY.md`).

## Data

**MAIL (`A`)**: course data, not redistributable. With the data pack from the authors: `python scripts/prepare_data_from_pack.py --pack <data_pack> --ds A`, then `python scripts/make_a24_list.py` (A24 list) and `python scripts/make_onehot_z.py` (adapter condition).

**Discogs-VI-Sub (`V`)**: pairs from the Discogs-VI-YT metadata (Zenodo 13983028, CC BY-NC-SA 4.0), 30 s mid-track clips from YouTube (not redistributed).

```bash
# the paper's 2,373 pairs (data_lists/): fetch the clips, convert to 24 kHz mono, split by clique -> data/ex/dataset_V
mkdir -p dvi_pairs && cp data_lists/pairs_v4_complete.csv dvi_pairs/pairs_sample.csv
FFMPEG=$(which ffmpeg) venv/bin/python src/166_fetch_pair_audio.py dvi_pairs/pairs_sample.csv dvi_pairs 12   # needs ffmpeg; rerun to retry failed videos
venv/bin/python src/167_prep_pairs.py $PWD/dvi_pairs        # "pairs 2373 of 2373 clips 4746" if every video is still online

# how the list was made (provenance, not needed to reproduce): 150 pairs per decade cell from the metadata, then those with both clips retrievable on 2026-11-26
curl -L -O https://zenodo.org/records/13983028/files/main.zip && unzip main.zip main/Discogs-VI-YT-20240701.jsonl      # 4.4 GB extracted
venv/bin/python src/build_pair_manifest.py main/Discogs-VI-YT-20240701.jsonl dvi_pairs/pairs_150.csv 150 0           # 3,150 pairs, sha256 35228dcf...
```

If YouTube answers "Sign in to confirm you're not a bot", `166` waits 30 minutes and retries; pass cookies through a wrapper (`YTDLP=<script running yt-dlp --cookies cookies.txt "$@">`).

## Reproducing the paper

Run from the repository root with `ERA_MARKET_ROOT` set; `<gpu>` is a GPU index.

### Levels 1 and 2: Table 1 and Figure 3

```bash
venv/bin/python src/eval_extra/pivot_report.py       # level 1: -> results/eval_extra/pivot_report.{md,png}
bash scripts/fetch_tierb.sh                          # level 2: per-clip embeddings of every evaluated set + V-probe feature slices (GitHub release, sha256-checked)
venv/bin/python src/eval_extra/tradeoff_fig.py && venv/bin/python src/eval_extra/pivot_table.py && venv/bin/python src/eval_extra/pivot_report.py
```

### Era probes (Sections 2.2, 2.3, 3.1)

```bash
venv/bin/python src/01_separate.py --ds A                          # Demucs: 24 kHz mono vocal / accompaniment stems
venv/bin/python src/02_embed.py --ds A --conds acc_norm            # MERT-v2-30s layer-wise embeddings
venv/bin/python src/02b_embed_muq.py --ds A --conds acc_norm       # MuQ
bash src/run_codec.sh <gpu>      # EnCodec round trip, embeddings, probes (layer / C by 5-fold CV) -> results/probe_codec_{mert,muq}_A.json
# V-probe (originals of Discogs-VI-Sub; layers 22 / 9, C from the MAIL probe)
venv/bin/python src/01_separate.py --ds V && venv/bin/python src/12_codec_resynth.py --ds V
venv/bin/python src/02_embed.py --ds V --conds acccodec_norm && venv/bin/python src/02b_embed_muq.py --ds V --conds acccodec_norm
venv/bin/python src/310_independent_probe.py                       # V-probe validation accuracy
venv/bin/python scripts/fig2_probe_confusion.py                    # Figure 2 and the statistics of Section 3.1
```

### Trained adapters of the paper (Release asset, 625 MB; replaces the training steps below)

```bash
bash scripts/fetch_adapters.sh all      # or `acestep` (304 MB) / `musicgen` (320 MB): download, sha256 check, unpack into ext/ACE-Step-1.5/ and lora/
```

`acestep`: era LoRA `ace_lora_out_aug_e3/final`, era adapters `ace_era_adapter_on_lora_aug_e24_dose5p0_s{0..3}`, static control `..._static_s0`. `musicgen`: `ax_onehot_pfx16{,_s1,_s2}`, `ax_shuf_pfx16_s{0,1,2}`, `ax_ctrlc_pfx16{,_s1,_s2}` (LEACE-z), each with the `lora/<name>_zstats.npz` that `99b_era_axis_gen.py` reads. They are the files of the paper (sha256 in `adapters/*.sha256` after unpacking). One edit: the ACE-Step era adapters stored an absolute path with a user name in `args['lora']`, now the relative path used here; tensors are unchanged (`adapters/acestep.PROVENANCE.txt` lists both hashes). The base-model weights are not included. Status: see `VERIFICATION.md`.

### ACE-Step 1.5 (generation and short training runs verified; paper-length training not run)

```bash
venv/bin/python src/136_ace_lora_data.py && venv/bin/python src/232_ace_lora_data_aug.py      # era LoRA training data
bash src/233_ace_lora_aug.sh <gpu>                                                           # era LoRA (r64, alpha 128, 3 epochs) -> ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
L=$ERA_MARKET_ROOT/ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
for s in 0 1 2 3; do ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_dose5p0_s$s era 24 5e-4 $s 5.0; done   # era adapter (24 epochs, lr 5e-4)
ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_static_s0 static 24 5e-4 0 1.0                              # static control
```

The inference settings of Table 1 / Figure 3 are selected by `src/eval_extra/pivot_ace_gen.py <setting> <s0|s1|s2|s3|static>` (fixed decoding seed: `PIVOT_FIXSEED=1`; V24: `PIVOT_DS=V`) and driven by `src/eval_extra/pivot_night.py <gpu>` (`NIGHT=2` for seeds 2, 3), `pivot_ace_sweep.sh`, `pivot_ace_v24.sh`, `pivot_ace_v24_cover05.sh` and `316_heldout_v24.sh {s0,s1,static}`.

### MusicGen-Melody adapter and controls (short training run verified; paper-length training and the controls not run)

```bash
venv/bin/python src/98_era_axis_lora.py --z A_eraz_onehot_s0 --name ax_onehot_pfx16 --prefix 16 --seed 0 --steps 3000 --bs 8 --lr 1e-4 --pdrop 0.1   # seeds 1, 2: --name ..._s1 --seed 1, ..._s2 --seed 2
venv_ess/bin/python src/eval_extra/pivot_hpcp.py                   # HPCP chroma for the melody condition
bash src/eval_extra/pivot_run.sh <gpu> <ds:chroma:seed> ...        # as run: A:acc:0 A:acc:1 A:acc:2 | V:mix:0 V:mix:1 V:mix:2 A:mix:1 | V:acc:0 V:acc:1 V:acc:2 A:mix:2
bash src/eval_extra/pivot_eval.sh <gpu>                            # probe embeddings, content scores, Table 1 aggregation
bash src/eval_extra/pivot_shuf.sh <gpu> <0|1|2>                    # shuffled-label control
# LEACE-z control (needs the Discogs-EffNet files discogs-effnet-bs64-1.pb, genre_discogs400-discogs-effnet-1.{pb,json} from https://essentia.upf.edu/models/ in ess_models/)
venv_ess/bin/python src/49a_tags_real.py   # loops over datasets A and B; B is not part of this release: it stops with an error after the A files are written
venv/bin/python src/03_stats.py --ds A && CLS=1 venv/bin/python src/97_era_encoder.py mert leace    # -> emb/A_eraz_mert_leacec0.0_s0.npy; seeds 1, 2 are `pivot_leace_*` jobs of pivot_night.py
HPCP_CHROMA=1 venv/bin/python src/99b_era_axis_gen.py --name ax_onehot_pfx16 --z A_eraz_onehot_s0 --gm 3 --ge 10 --outdir gen_demo_old_adapter --seeds 0 --eras neutral 1960s 1970s 1980s 1990s 2000s 2010s   # first A24 full-mix seed; needs lora/ax_onehot_pfx16{,_zstats.npz} (train above, or `bash scripts/fetch_adapters.sh musicgen`)
```

### Baselines

```bash
bash src/215_stemfx_pipeline.sh <gpu> stemfx_gen proto && bash src/215_stemfx_pipeline.sh <gpu> stemfx_contrast contrast 10 2      # StemFX (venv_stemfx)
(cd ext/MuseControlLite && ../../venv_mcl/bin/python ../../src/27_musecontrol.py --seeds 0 1)                                  # MuseControlLite -> mcl_gen/
# SongEcho base / large: `pivot_songecho_*` jobs of src/eval_extra/pivot_night.py (src/100_songecho_sao.py; bash scripts/setup_external.sh t2m first)
venv/bin/python src/07_generate.py --n 24 --eras neutral 1960s 1980s 2010s --seeds 0 1 2    # MusicGen-Melody prompts (original command not recorded; inferred from pivot_eval.sh)
```

### Evaluation of a generated set

```bash
ERAS=neutral,1960s,1970s,1980s,1990s,2000s,2010s GENDIR=<set> venv/bin/python src/10_eval_gen.py --out results/<set>_eval.json --train_cond acccodec_norm --seeds 0 --probe_mert probe_codec_mert_A.json --probe_muq probe_codec_muq_A.json
#   V24 sets: src/315_heldout_v24.py probe ... instead; V-probe read-out: venv/bin/python src/310_independent_probe.py <set>
export PYTHONPATH=src:pylibs_clews:ext/clews
venv/bin/python -u src/eval_extra/pivot_score.py <set>               # CLEWS top-1 / distance and chroma scores
venv/bin/python -u src/eval_extra/clews_content.py --extra_root eval_extra_tmp   # anchors, StemFX, MuseControlLite
venv/bin/python -u src/eval_extra/pivot_leakage.py                   # near-duplicate check MAIL / Discogs-VI-Sub
```

## Names and notes

| Paper | Code |
|---|---|
| MAIL / Discogs-VI-Sub | dataset `A` / dataset `V` (`data/ex/dataset_{A,V}`) |
| A24 / V24 | first 4 validation clips per decade of `A` (`gen/picked.txt`) / `results/heldout_V24_clips.txt` |
| MusicGen adapter, shuffled-label, LEACE-z | `ax_onehot_pfx16`, `ax_shuf_pfx16_s{0,1,2}`, `ax_ctrlc_pfx16` (seeds `_s1`, `_s2`) |
| ACE-Step era adapter, static control, era LoRA | `ace_era_adapter_on_lora_aug_e24_dose5p0_s{0..3}`, `..._static_s0`, `ace_lora_out_aug_e3` |

Several scripts patch each other by exact text, so files in `src/` must keep their names and content. `CHANGES.md` lists every difference from the original scripts (only the hard-coded working directory). Docstrings still say `~/era_market`; `src/100_songecho_sao.py` still says "NOT run" although its outputs are in Table 1; `--pdrop` of `98_era_axis_lora.py` is parsed but unused (`--zdrop` acts).

## License

Apache-2.0 for the code (`LICENSE`). `data_lists/` is derived from Discogs-VI-YT metadata (CC BY-NC-SA 4.0). The Tier B release asset holds embeddings only, no audio: per-clip embeddings and probe outputs of the evaluated sets, and `V_feature_slices.npz` (MERT layer 22 and MuQ layer 9 features of the 4,746 Discogs-VI-Sub clips); like the Discogs-VI-Sub clips they are derived from, these are shared for non-commercial use under CC BY-NC-SA 4.0. External code, models and data keep their own licenses (`THIRD_PARTY.md`); the MusicGen-Melody, MERT and MuQ weights are CC-BY-NC-4.0, so derived results are for non-commercial use. The adapters (Release asset) hold weights only, no audio; they were trained on clips of the MAIL course data, those for MusicGen-Melody derive from CC-BY-NC-4.0 weights, and both bundles are shared for non-commercial research use (CC BY-NC 4.0).
