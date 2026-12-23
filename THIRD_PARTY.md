# Third-party code, models and data

Nothing below is copied into this repository: the code is cloned at a pinned commit by `scripts/setup_external.sh`, models are downloaded from their official hosts, datasets are obtained from their owners. Check each upstream license before reuse; the licenses listed were read from the upstream pages when this repository was assembled (GitHub / Hugging Face / PyPI / Zenodo metadata).

## Code that is cloned or installed

| Component | Used for | Source and pinned revision | License |
|---|---|---|---|
| ACE-Step 1.5 | diffusion cover model, LoRA and era-adapter training / inference (`ext/ACE-Step-1.5`) | https://github.com/ace-step/ACE-Step-1.5 @ `ca1e85fe9430179831e6bc6be790c332190a3866` | MIT |
| CLEWS | cover-song retrieval for the content-preservation metric (`ext/clews`) | https://github.com/sony/clews @ `517de18676e08799b51c6597a0f2af61f7a70799` | MIT |
| MuseControlLite | baseline (`ext/MuseControlLite`) | https://github.com/fundwotsai2001/MuseControlLite @ `306f561f790b397824259c73bd41fb2acb23a73a` | MIT |
| Text-to-Music control family (SongEcho base / large) | baselines (`ext/Text-to-Music_control_family`) | Hugging Face `fundwotsai2001/Text-to-Music_control_family` @ `5b01e10b009dc21a98294b848898426051b5a1a7` | MIT (model card) |
| Demucs 4.1.0 | source separation (htdemucs) | PyPI `demucs`, https://github.com/facebookresearch/demucs | MIT |
| MuQ 0.1.0 | MuQ embeddings | PyPI `muq`, https://github.com/tencent-ailab/MuQ | MIT |
| concept-erasure 0.2.4 | LEACE control | PyPI `concept-erasure` | MIT |
| StemFX 0.2.0 | StemFX baselines | PyPI `stemfx` | MIT |
| PEFT, transformers, torch, torchaudio, librosa, scikit-learn, scipy, soundfile, pyloudnorm, nnAudio, matplotlib | see `requirements/` | PyPI | their own licenses (mostly Apache-2.0 / BSD / MIT) |
| Essentia (`essentia-tensorflow`) | HPCP chroma and Discogs-EffNet tags (`venv_ess`) | PyPI `essentia-tensorflow` | AGPL-3.0 (used as an installed library only, not redistributed here) |
| yt-dlp, ffmpeg | fetching the Discogs-VI-Sub audio | PyPI `yt-dlp`; an `ffmpeg` binary | see upstream |

## Models (weights downloaded at run time)

| Model | Pinned revision | License |
|---|---|---|
| `facebook/musicgen-melody` (MusicGen-Melody 1.5B) | `68d653a95788ec0d2b0abccab22c0b3a200c2d90` | CC-BY-NC-4.0 |
| `m-a-p/MERT-v2-30s` | `0c0c8c6f6e04dcc39d96f94e0be9978a74848906` (pinned in `src/mert_util.py`) | CC-BY-NC-4.0 |
| `OpenMuQ/MuQ-large-msd-iter` | `0562a57814f6f8bbd9fdea0a25921a2fce1a841a` | CC-BY-NC-4.0 |
| `facebook/encodec_32khz` | `d0c45384f6c44db055f78200cfdcb9c1c8706727` | see the model card (no license tag on the Hub) |
| `ACE-Step/Ace-Step1.5` (`acestep-v15-turbo`) | downloaded by the ACE-Step code | MIT (Hub tag) |
| `stabilityai/stable-audio-open-1.0` (base of SongEcho / MuseControlLite) | `f21265c1e2710b3bd2386596943f0007f55f802e` | Stability AI community license ("other" on the Hub) |
| Demucs `htdemucs` | via `demucs.pretrained.get_model("htdemucs")` | MIT |
| CLEWS checkpoint `dvi-clews` | Zenodo 10.5281/zenodo.15045900, `clews.zip` (md5 `1cc63438b41f7b4421ad67be7fe0cd15`), member `dvi-clews/checkpoint_best.ckpt` sha256 `227eb14cb04272d14477c436912b9dde3ccab66d4ba7cdffb1f68e31a26d34ea` (the file used for the report) | MIT (Zenodo record) |

The Hugging Face hashes are the snapshots recorded in the project notes (`repro/environment.txt` of the original project, 2026-11-03).

## Released adapters (GitHub Release asset, not in git)

| Bundle | Content | Base model | License of the release |
|---|---|---|---|
| `adapters_musicgen.tar.gz` | 9 LoRA adapters with prefix projection (`ax_onehot_pfx16`, `ax_shuf_pfx16_s*`, `ax_ctrlc_pfx16*`) and their z statistics | `facebook/musicgen-melody` (CC-BY-NC-4.0) | CC BY-NC 4.0, non-commercial |
| `adapters_acestep.tar.gz` | era LoRA, 4 era adapters, 1 static control | `ACE-Step/Ace-Step1.5` `acestep-v15-turbo` (MIT) | non-commercial research use (CC BY-NC 4.0): trained on clips of the MAIL course data, which is not redistributable; no audio is included |

## Datasets

| Dataset | Role | Availability |
|---|---|---|
| MAIL (called dataset `A` in the code) | training and validation of the generators, A24 | course data, not redistributable; see README |
| Discogs-VI-YT (Discogs-VI metadata with YouTube links) | source of Discogs-VI-Sub (dataset `V` in the code) | metadata license CC BY-NC-SA 4.0 (as recorded in the project notes); the YouTube audio is fetched by the user and is not redistributed |

## Ideas that are re-implemented, not copied

`src/era_adapter.py` follows the zero-initialised feature-wise modulation idea of SongEcho (IA-EiLM); `src/211_stemfx_baseline.py` wraps the StemFX package; `src/143_hpcp_chroma.py` follows the Da-TACOS / acoss HPCP recipe. No third-party source file is vendored in this repository.
