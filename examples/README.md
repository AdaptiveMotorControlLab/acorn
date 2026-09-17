# Examples

Jupyter demos live in [`notebooks/`](notebooks/). Start there if you
want a walkthrough rather than a script.

Run a frozen notes training command with `python examples/<file>.py`. There is
no `examples/run.py` selector.

Library `TrainConfig` defaults stay `offset36_gru` / AdamW `3e-5` /
`batch_size=256` / `window=256`. Cluster and notes hypers are overlays in these
files, not library defaults.

Four training recipes appear here: `offset36_gru` (Perich/Hippo Offset36_multi),
`offset36_gru_advdec` (macaque mgd14), `offset36_cebra` (sklearn `CEBRA.fit`
singles), and `offset36_ctc` (sequence). One dataset versus all four Dryad
corpora uses the same `offset36_ctc` recipe; Multi is NLP10, NLP21, Speech24,
and Speech45 together.

Eval modules (`eval_*.py`) are helpers: import and call them with a
`TrainResult`, or pass `--help` (`python examples/eval_perich.py --help`).
Running `python examples/eval_*.py` does not reproduce cluster eval jobs.

Training scripts accept optional `--output-dir`, which writes via
[`save_run.py`](save_run.py).

Keep [`offset36_gru_advdec.py`](offset36_gru_advdec.py),
[`demo_time_bin.py`](demo_time_bin.py), and
[`perich_supervised.py`](perich_supervised.py).

| notes line | example file | recipe | source |
| --- | --- | --- | --- |
| `python single_runai_time.py` | `perich_cebra_adv.py` | `offset36_cebra` | `acorn_single_one_run_time.py` |
| `python single_runai_time_no_noise.py` | `perich_cebra_time_adv.py` | `offset36_cebra` | `acorn_single_one_run_time_no_noise_time.py` |
| `python runai_perich_cebra.py` | `perich_cebra.py` | `offset36_cebra` | `acorn_single_one_run_time.py` |
| `python runai_perich_cebra_time.py` | `perich_cebra_time.py` | `offset36_cebra` | `acorn_single_one_run_time_no_noise_time.py` |
| `python multi_runai_final.py` | `perich_multi_oneshot.py` | `offset36_gru` | `macorn_perich_old_time_noise.py` |
| `python macorn_perich_old_time.py` | `perich_multi.py` | `offset36_gru` | `macorn_perich_old_time.py` |
| `python multi_runai_final_no_noise.py` | `perich_multi_time.py` | `offset36_gru` | `macorn_perich_time_time_based_no_noise.py` |
| `python multi_runai_final_hippo.py` | `hippo_multi.py` | `offset36_gru` | `macorn_perich_old_hippo.py` |
| `python multi_runai_final_hippo.py` (time) | `hippo_multi_time.py` | `offset36_gru` | `macorn_perich_old_hippo.py` |
| `python multi_runai_final_hippo_all.py` | `hippo_all.py` | `offset36_gru` | `macorn_perich_old_hippo_all.py` |
| `python multi_runai_final_hippo_all.py` (time) | `hippo_all_time.py` | `offset36_gru` | `macorn_perich_old_hippo_all.py` |
| `python runai_hippo_single.py` | `hippo_cebra.py` | `offset36_cebra` | `hippo_train.py` |
| `python runai_hippo_single.py` (adv) | `hippo_cebra_adv.py` | `offset36_cebra` | `hippo_train.py` |
| `python runai_hippo_single.py` (adv time) | `hippo_cebra_adv_time.py` | `offset36_cebra` | `hippo_train.py` |
| `python runai_hippo_cebra_time.py` | `hippo_cebra_time_mlp.py` | `offset36_cebra` | `hippo_train_det.py` |
| `python hippo_script.py` | `eval_hippo.py` | helper | `hippo_script.py` |
| `python perich_script.py` | `eval_perich.py` | helper | `perich_script.py` |
| `python multi_perich_script.py` | `eval_perich_multi.py` | helper | `multi_perich_script.py` |
| `python multi_hippo_script.py` | `eval_hippo_multi.py` | helper | `multi_hippo_script.py` |
| `python save_details.py` | `eval_details.py` | helper | `save_details.py` |
| `python save_details_hippo.py` | `eval_details_hippo.py` | helper | `save_details_hippo.py` |
| `python runai_hippo_single_emb.py` / `hippo_embedding.py` | `hippo_embedding.py` | `offset36_cebra` | `hippo_train.py` |
| `python multi_embedding_script.py` | `eval_embeddings_hippo_multi.py` | helper | `multi_embedding_script.py` |
| `python hippo_embedding.py` | `hippo_embedding.py` | `offset36_cebra` | `hippo_train.py` |
| `python consistency_calculator.py --points 3000` | `eval_consistency.py` | helper | `consistency_calculator.py` |
| `python embeddings_plot.py` | `eval_plot_embeddings.py` | helper | `embeddings_plot.py` |
| macaque n1 jango | `macaque_n1_jango.py` | `offset36_gru_advdec` | monkey_gru mgd14 |
| macaque n1 mihili_co | `macaque_n1_mihili_co.py` | `offset36_gru_advdec` | monkey_gru mgd14 |
| macaque n1 mihili_rt | `macaque_n1_mihili_rt.py` | `offset36_gru_advdec` | monkey_gru mgd14 |
| macaque n1 pop | `macaque_n1_pop.py` | `offset36_gru_advdec` | monkey_gru mgd14 |
| macaque multi | `macaque_multi.py` | `offset36_gru_advdec` | monkey_gru mgd14 |
| NLP10 ACORN | `sequence_nlp10.py` | `offset36_ctc` | NLP10 |
| NLP21 ACORN | `sequence_nlp21.py` | `offset36_ctc` | NLP21 |
| Speech24 ACORN | `sequence_speech24.py` | `offset36_ctc` | Speech24 |
| Speech45 ACORN | `sequence_speech45.py` | `offset36_ctc` | Speech45 |
| NLP10 without adversarial training | `sequence_nlp10_baseline.py` | `offset36_ctc` | NLP10 |
| NLP21 without adversarial training | `sequence_nlp21_baseline.py` | `offset36_ctc` | NLP21 |
| Speech24 without adversarial training | `sequence_speech24_baseline.py` | `offset36_ctc` | Speech24 |
| Speech45 without adversarial training | `sequence_speech45_baseline.py` | `offset36_ctc` | Speech45 |
| Multi ACORN | `sequence_multi.py` | `offset36_ctc` | all four Dryad corpora |
| Multi without adversarial training | `sequence_multi_baseline.py` | `offset36_ctc` | all four Dryad corpora |
| sequence greedy CER | `eval_sequence.py` | helper | `evaluate_sequence_sessions` |
| sequence LM rescoring | `eval_sequence_lm.py` | helper | `rescore_export` |
| noise eval | `eval_noise.py` | helper | `single_under_noise.py` |
| adv eval | `eval_adv.py` | helper | `multi_under_adv.py` |
| embeddings eval | `eval_embeddings.py` | helper | `embeddings_plot.py` |

`fair.py` is data prep (not listed here).
