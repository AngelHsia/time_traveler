# Time-Traveler: Shifting Cover Songs Across Eras

Code for the report *Time-Traveler: Shifting Cover Songs Across Eras* (James Christian, Jefferson Dionisio, Liang-Yu Hsia).
We condition two cover-song generators, ACE-Step 1.5 and MusicGen-Melody, on a target decade and measure how far each generated cover moves toward that decade (**Era Gap**, from probes on MERT-v2 and MuQ embeddings) and how much of the original accompaniment it keeps (**CLEWS** retrieval).

![Overview of Time-Traveler](docs/method.png)

## Installation

```bash
git clone https://github.com/AngelHsia/time_traveler.git && cd time_traveler
export ERA_MARKET_ROOT=$PWD && mkdir -p logs          # all scripts run from the repository root
bash scripts/setup_envs.sh main                       # ./venv (Python 3.11, needs uv)
bash scripts/setup_external.sh code pylibs clews      # ACE-Step, CLEWS, MuseControlLite at pinned commits; CLEWS checkpoint (2.4 GB)
# only for ACE-Step:
bash scripts/setup_envs.sh ace                        # ./venv_ace
(cd ext/ACE-Step-1.5 && ../../venv_ace/bin/python -m acestep.model_downloader)   # ACE-Step weights (9.4 GB)
```

The baselines and the chroma feature use three more environments (`bash scripts/setup_envs.sh mcl|stemfx|ess`). They are separate because their PyTorch and NumPy versions conflict. Exact versions: `requirements/*.lock.txt` (main environment: PyTorch 2.5.1, CUDA 12.4). Tested on Linux with RTX A6000 GPUs. MERT, MuQ, MusicGen and the other backbones are downloaded from the Hugging Face Hub on first use.

## Pretrained adapters and evaluation embeddings

| Download | Content | Command |
|---|---|---|
| Release `v1.1` (625 MB) | ACE-Step era LoRA, era adapters and static control; MusicGen-Melody adapters with the shuffled-label and LEACE controls | `bash scripts/fetch_adapters.sh all` |
| Release `v1.0` (236 MB) | per-clip embeddings and probe outputs of the 111 evaluated sets, features of the V-probe | `bash scripts/fetch_tierb.sh` |

Both are checked against their sha256 and unpacked in place. They contain no audio and no base-model weights.

## Data

**MAIL** (training data of the adapters) is a private course dataset and cannot be shared. With the data pack from the authors:

```bash
venv/bin/python scripts/prepare_data_from_pack.py --pack <data_pack> --ds A
venv/bin/python scripts/make_a24_list.py              # the 24 development clips (A24)
venv/bin/python scripts/make_onehot_z.py              # decade condition of the MusicGen adapter
```

**Discogs-VI-Sub** (evaluation data): cover pairs from the Discogs-VI-YT metadata, with 30 s clips fetched from YouTube. The 2,373 pairs of the report are in `data_lists/pairs_v4_complete.csv`:

```bash
mkdir -p dvi_pairs && cp data_lists/pairs_v4_complete.csv dvi_pairs/pairs_sample.csv
FFMPEG=$(which ffmpeg) venv/bin/python src/166_fetch_pair_audio.py dvi_pairs/pairs_sample.csv dvi_pairs 12   # download the clips (needs ffmpeg); rerun to retry failed videos; if YouTube asks to sign in, see docs/REPRODUCE.md
venv/bin/python src/167_prep_pairs.py $PWD/dvi_pairs  # 24 kHz mono, split by clique -> data/ex/dataset_V ("pairs 2373 of 2373 clips 4746" if all videos are still online)
```

To rebuild the candidate list from the metadata (Zenodo 13983028, CC BY-NC-SA 4.0): 150 pairs per decade cell, 3,150 pairs; the report's list keeps those whose two videos could be downloaded on 2026-11-26.

```bash
curl -L -O https://zenodo.org/records/13983028/files/main.zip && unzip main.zip main/Discogs-VI-YT-20240701.jsonl
venv/bin/python src/build_pair_manifest.py main/Discogs-VI-YT-20240701.jsonl dvi_pairs/pairs_150.csv 150 0
```

## Results

Era Gap on non-source requests and CLEWS top-1 of the accompaniment (A24, 24 clips). All systems, confidence intervals and the held-out V24 clips: [`results/eval_extra/pivot_report.md`](results/eval_extra/pivot_report.md).

| System | Era Gap, MERT-v2 probe | Era Gap, MuQ probe | CLEWS top-1 |
|---|---:|---:|---:|
| MusicGen adapter | +0.566 | +0.449 | 0.506 |
| MusicGen shuffled-label control | +0.024 | +0.035 | 0.569 |
| ACE-Step era adapter (dose 5, cover 0.5) | +0.221 | +0.210 | 0.037 |
| ACE-Step static control (cover 0.5) | +0.022 | +0.013 | 0.058 |
| SongEcho base | +0.049 | +0.027 | 0.872 |
| MuseControlLite | +0.085 | +0.058 | 0.883 |
| StemFX | +0.009 | +0.001 | 1.000 |

Regenerate Table 1 and Figure 3 (`results/eval_extra/pivot_report.png`) from the stored results, or recompute them from the evaluation embeddings:

```bash
venv/bin/python src/eval_extra/pivot_report.py        # -> results/eval_extra/pivot_report.{md,png}
bash scripts/fetch_tierb.sh && venv/bin/python src/eval_extra/tradeoff_fig.py && venv/bin/python src/eval_extra/pivot_table.py && venv/bin/python src/eval_extra/pivot_report.py
```

## Training and generation

ACE-Step 1.5 (`<gpu>` is a GPU index; the downloaded adapters replace the training steps):

```bash
venv/bin/python src/136_ace_lora_data.py && venv/bin/python src/232_ace_lora_data_aug.py     # era LoRA training data
bash src/233_ace_lora_aug.sh <gpu>                                                          # era LoRA (3 epochs) -> ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
L=$ERA_MARKET_ROOT/ext/ACE-Step-1.5/ace_lora_out_aug_e3/final
for s in 0 1 2 3; do ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_dose5p0_s$s era 24 5e-4 $s 5.0; done   # era adapter, 4 seeds
ERA_LORA=$L bash src/222_era_adapter.sh <gpu> on_lora_aug_e24_static_s0 static 24 5e-4 0 1.0                              # static control
# generation with an era adapter
cd ext/ACE-Step-1.5 && $ERA_MARKET_ROOT/venv_ace/bin/python $ERA_MARKET_ROOT/src/221_era_adapter_gen.py --lora ace_lora_out_aug_e3/final --adapter ace_era_adapter_on_lora_aug_e24_dose5p0_s0 --dose 5.0 --strength 0.5 --outdir gen_ace --seeds 0
```

MusicGen-Melody:

```bash
venv/bin/python src/98_era_axis_lora.py --z A_eraz_onehot_s0 --name ax_onehot_pfx16 --prefix 16 --seed 0 --steps 3000 --bs 8 --lr 1e-4 --pdrop 0.1   # seeds 1, 2: --name ..._s1 --seed 1, ..._s2 --seed 2
venv_ess/bin/python src/eval_extra/pivot_hpcp.py       # HPCP chroma of the melody condition
HPCP_CHROMA=1 venv/bin/python src/99b_era_axis_gen.py --name ax_onehot_pfx16 --z A_eraz_onehot_s0 --gm 3 --ge 10 --outdir gen_musicgen --seeds 0 --eras neutral 1960s 1970s 1980s 1990s 2000s 2010s
```

The remaining commands (era probes, controls, baselines, scoring a generated set, the inference settings of Table 1) are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Repository layout

| Path | Content |
|---|---|
| `src/` | pipeline scripts, numbered in the order they were written; `src/eval_extra/` is the Table 1 / Figure 3 pipeline |
| `scripts/` | setup and download helpers |
| `requirements/` | pinned environments |
| `data_lists/` | the Discogs-VI-Sub pair list and manifest |
| `results/` | stored probe results, Table 1 and figure |
| `docs/` | full command list, what was tested, changes to the original scripts |

Scripts in `src/` patch each other by exact text, so keep their names and contents.

## Notes

- Table 1 and the figure are regenerated exactly from the released files. Newly generated audio gives close but not identical numbers: ACE-Step does not fix its sampling seed by default and YouTube clips change over time.
- Only short training runs (a few steps or epochs on 48 clips) were run when preparing this repository, not the full-length training. What was tested and what was not: [`docs/VERIFICATION.md`](docs/VERIFICATION.md).

## Citation

```bibtex
@misc{timetraveler2026,
  title  = {Time-Traveler: Shifting Cover Songs Across Eras},
  author = {Christian, James and Dionisio, Jefferson and Hsia, Liang-Yu},
  year   = {2026},
  url    = {https://github.com/AngelHsia/time_traveler}
}
```

## License

Code: Apache-2.0 (`LICENSE`). The pair lists, evaluation embeddings and adapters are for non-commercial use only (CC BY-NC-SA 4.0 / CC BY-NC 4.0). Third-party code, models and data keep their own licenses; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
