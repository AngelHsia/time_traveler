# Stored results

Aggregate results copied unchanged from the original project (119 files, 12 MB); nothing here is generated audio or an embedding of an audio clip.

| Path | Content | Produced by |
|---|---|---|
| `probe_codec_mert_A.json`, `probe_codec_muq_A.json` | MAIL probes on real and EnCodec-resynthesised accompaniment: layer and C chosen by 5-fold CV on the training split, validation accuracy (the V-probe reads C from `conds.acccodec_norm.C`) | `src/run_codec.sh` / `src/04_probe.py` |
| `heldout_V24_clips.txt`, `heldout_V24_freeze.sha256`, `heldout_V24_protocol.txt` | V24 selection (4 validation originals per decade of Discogs-VI-Sub, seed 0), checksums frozen before generation, protocol | `src/315_heldout_v24.py select` |
| `eval_extra/pivot_table.json`, `pivot_table.txt` | Era Gap per system (bootstrap, 24 clips) | `src/eval_extra/pivot_table.py` |
| `eval_extra/tradeoff_clews.json`, `.txt`, `.png` | CLEWS scores per system and the trade-off figure (input of `pivot_report.py`) | `src/eval_extra/tradeoff_fig.py` |
| `eval_extra/clews_content.json`, `.txt` | content scores of the anchors, StemFX and MuseControlLite | `src/eval_extra/clews_content.py` |
| `eval_extra/pivot_content/<set>.json` | per-clip CLEWS / chroma scores of each generated set | `src/eval_extra/pivot_score.py` |
| `eval_extra/pivot_leakage.json` | nearest-neighbour check between the generator training data and the evaluation clips | `src/eval_extra/pivot_leakage.py` |
| `eval_extra/pivot_protocol.txt` | protocol and commands of the pivot runs, as written at the time | |
| `eval_extra/pivot_report.md`, `pivot_report.png` | Table 1 (both parts) and Figure 3 | `src/eval_extra/pivot_report.py` (rebuilt byte-identical from the files above) |

Not included: the per-clip evaluation files `results/<set>_eval.json` and `results/<set>_eval_emb.npz` (inputs of `pivot_table.py` and `tradeoff_fig.py`), generated audio, checkpoints.
