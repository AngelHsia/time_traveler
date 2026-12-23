# Discogs-VI-Sub lists

Metadata only, no audio. Selected from the Discogs-VI-YT metadata (Zenodo record 13983028, release 20240701), so they keep its license, CC BY-NC-SA 4.0.

| File | Rows | Content |
|---|---|---|
| `pairs_v4_complete.csv` | 2,373 | The cover pairs of the report: both versions were retrievable from YouTube on 2026-11-26. Selected by `src/build_pair_manifest.py <jsonl> pairs.csv 150 0` (3,150 pairs) and kept when both clips were fetched by `src/166_fetch_pair_audio.py`. Use it as `pairs_sample.csv` of the fetch step. |
| `manifest_V.csv` | 4,746 | The manifest `src/167_prep_pairs.py` writes for these pairs, without the `audio_path` column (row order = row order of the V feature files). |

`sha256`: `pairs_v4_complete.csv` b3ac9a7151381cea443c6b62290cd62269698fc7168d32177d315326a025aeb5, `manifest_V.csv` 86e63b10c4f173049bc7d290d0a0964c891a68fce47adf58f4fd8046d2d462a4.
