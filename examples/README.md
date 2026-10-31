# Examples: training scripts and evaluation helpers

One training script per experiment of the paper (*Robust neural embeddings enable
recalibration-free neural decoders*), plus variants and evaluation helpers. New to ACORN? Start with
the demo notebooks, or read [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html).

| Where | What it is |
| --- | --- |
| [`notebooks/`](notebooks/README.md) | Nine demo notebooks, saved with their outputs; start with `demo_macaque_com`. Run times and hardware: the [demo table](../README.md#demo-notebooks) and each notebook's Requirements table. |
| `examples/*.py` (this folder) | One training script per paper experiment. The macaque and most Perich scripts train for fewer steps than the paper's Methods (macaque: 2,500 or 10,000 against 20,000; Perich: 2,500 to 10,000 against 40,000), and some Perich scripts differ in width, learning rate or batch size. |
| [`reproduction/`](reproduction/README.md) | Every paper experiment at its full training schedule, one command each. |

The [Reproduce the paper](../docs/reproduce.md) page maps every paper figure and table to its experiment ids.

## Paper experiments

`python examples/reproduction/run.py list` prints one entry per experiment (named as in the paper, for example `nlp21-acorn` or `macaque-iwj-acorn`), `run <id>` trains it and `eval <run-dir>` re-scores a saved run. The scripts in this folder are quick entry points and variants.

## Naming

Training scripts are named `<dataset>_<model>[_<variant>].py`.

- Dataset: `macaque` (the four macaque motor datasets together), `macaque_iwj`,
  `macaque_com`, `macaque_rtm`, `macaque_pgp` (IW-J, CO-M, RT-M, PG-P), `perich` (the 111-session
  Perich dataset), `nlp10`, `nlp21`, `speech24`, `speech45`, `language` (all four language
  datasets together) and `hippocampus` (beyond the paper).
- Model: `acorn`, `acorn_multi` (one model trained jointly on several datasets), `cebra`
  (ACORN with the adversarial term removed), `acorn_rn` (ACORN-RN, random noise
  in place of the worst-case perturbation).
- Variant: `selfsup` (self-supervised, time-contrastive encoder; the default is supervised,
  behavior-guided),
  `matched` (single-dataset ACORN trained with the ACORN-Multi settings), `full_session`,
  `defaults` (library defaults, not a paper experiment).
- Evaluation scripts are named `eval_<what>[_<dataset>].py`.

## How to run

The scripts are in the repository, not in the pip package. Install ACORN (see
[Installation](../docs/start/installation.md); a clone with `pip install -e ".[dev]"` works),
then run a script from anywhere:

```bash
export ACORN_DATA_DIR=/path/to/data     # where datasets are downloaded (default ./data)
export ACORN_DOWNLOAD_YES=1             # do not wait for the download confirmation prompt

python examples/macaque_iwj_acorn.py --help
python examples/macaque_iwj_acorn.py --output-dir runs/iwj --seed 42
```

`--help` prints what the script trains, with the paper figure or table, and its settings.
Every training script accepts `--output-dir` (write the run, see [Saving runs](#saving-runs)) and
`--seed` (default 42; the paper averages over five seeds). Language and macaque datasets need Dryad
credentials, see [Data sources](../docs/guides/data-sources.md). Each script holds its own settings; the library defaults of `TrainConfig` differ.

Three training recipes appear here. `offset36_gru` trains the motor models (ACORN, ACORN-Multi)
and `offset36_cebra` trains the single-session Perich and hippocampus models with CEBRA's fit
loop. `offset36_ctc` trains the language models. "offset36" is the 36-bin receptive field of the
encoder.

## Reproduce the paper

| Paper item | Scripts | Dataset |
| --- | --- | --- |
| Fig. 1E-H, Fig. 2, Table 12, Figs. 7-9: ACORN | [`nlp10_acorn.py`](nlp10_acorn.py), [`nlp21_acorn.py`](nlp21_acorn.py), [`speech24_acorn.py`](speech24_acorn.py), [`speech45_acorn.py`](speech45_acorn.py) | NLP10, NLP21 (handwriting), Speech24, Speech45 (speech) |
| the same, CEBRA | [`nlp10_cebra.py`](nlp10_cebra.py), [`nlp21_cebra.py`](nlp21_cebra.py), [`speech24_cebra.py`](speech24_cebra.py), [`speech45_cebra.py`](speech45_cebra.py) | as above |
| the same, ACORN-Multi | [`language_acorn_multi.py`](language_acorn_multi.py) (ablation without the adversarial term: [`language_cebra_multi.py`](language_cebra_multi.py)) | the four language datasets |
| Fig. 3 | the NLP21 and Speech45 runs above, then [`eval_post_lm_language.py`](eval_post_lm_language.py) | NLP21, Speech45 |
| Fig. 4, Table 13: ACORN | [`macaque_com_acorn.py`](macaque_com_acorn.py), [`macaque_rtm_acorn.py`](macaque_rtm_acorn.py), [`macaque_iwj_acorn.py`](macaque_iwj_acorn.py), [`macaque_pgp_acorn.py`](macaque_pgp_acorn.py) | CO-M, RT-M, IW-J, PG-P |
| Fig. 4F, Table 13: ACORN-Multi | [`macaque_acorn_multi.py`](macaque_acorn_multi.py) | the four macaque datasets |
| Fig. 5, Fig. 10, Tables 14-16: supervised setting | ACORN [`perich_acorn.py`](perich_acorn.py), CEBRA [`perich_cebra.py`](perich_cebra.py), ACORN-Multi [`perich_acorn_multi.py`](perich_acorn_multi.py) | Perich (111 sessions) |
| Fig. 5, Fig. 10, Tables 14-16: self-supervised setting | ACORN [`perich_acorn_selfsup.py`](perich_acorn_selfsup.py), CEBRA [`perich_cebra_selfsup.py`](perich_cebra_selfsup.py), ACORN-Multi [`perich_acorn_multi_selfsup.py`](perich_acorn_multi_selfsup.py) | Perich |
| Fig. 5 and Fig. 10 test-time perturbations | [`eval_robustness_perich.py`](eval_robustness_perich.py), [`eval_robustness_perich_multi.py`](eval_robustness_perich_multi.py), built on [`eval_noise.py`](eval_noise.py) (Gaussian sigma = 0.75) and [`eval_adv.py`](eval_adv.py) (PGD, epsilon = 0.5, 10 steps) | Perich |
| Table 1 (ACORN-RN control, Supplementary Note 2) | [`perich_acorn_rn_multi.py`](perich_acorn_rn_multi.py) for Perich; for the other datasets set `AdvConfig(style="oneshot")` in the ACORN script | Perich |
| Embedding consistency | [`eval_consistency.py`](eval_consistency.py) | Perich |

For the full training schedules, use [`reproduction/`](reproduction/README.md). The single-dataset Perich scripts train one session (CO-C 1); edit
`dataset_keys` to run the others of the 111 sessions. For the macaque CEBRA baseline, set
`AdvConfig(enabled=False)` in the ACORN script. The published baselines (ADAN,
CycleGAN, FDA, CORP, Brain2Qwerty, POYOP, S5, LFADS, GPFA, GRU, GRU-ADV; see the
[glossary](https://adaptivemotorcontrollab.github.io/acorn/concepts/glossary.html)) enter the
comparison through the numbers in the paper's tables.

## Ablations and variants

| Script | What it is |
| --- | --- |
| [`perich_acorn_multi_no_clb.py`](perich_acorn_multi_no_clb.py) | ACORN-Multi on Perich, 40,000 steps |
| [`perich_acorn_multi_supervised.py`](perich_acorn_multi_supervised.py) | Supervised ACORN-Multi on Perich, decoder fitted on clean embeddings, 40,000 steps |
| [`perich_acorn_no_clb.py`](perich_acorn_no_clb.py) | Variant of `perich_acorn.py` |
| [`perich_acorn_matched.py`](perich_acorn_matched.py), [`perich_acorn_matched_no_clb.py`](perich_acorn_matched_no_clb.py) | Single-session ACORN (CO-C 1) with the ACORN-Multi settings; compare with [`compare_runs.py`](compare_runs.py) |
| [`perich_acorn_matched_rt_m.py`](perich_acorn_matched_rt_m.py), [`perich_acorn_matched_rt_m_no_clb.py`](perich_acorn_matched_rt_m_no_clb.py) | Same on RT-M session 3, the session of the demo notebook `demo_perich_single` |
| [`macaque_iwj_acorn_defaults.py`](macaque_iwj_acorn_defaults.py) | ACORN on IW-J with the library defaults: the shortest end-to-end run, not a reproduction |
| [`compare_runs.py`](compare_runs.py) | Writes a CSV table comparing two saved runs |

To get another variant, copy a script and edit its `TrainConfig`: `adv=AdvConfig(enabled=False)`
removes the adversarial term (CEBRA), `AdvConfig(style="oneshot")` gives ACORN-RN
and `conditional="time"` makes the encoder self-supervised.

## Evaluation scripts

The `eval_*.py` files are helpers, not training scripts. Each one defines a function that takes a
`TrainResult` (from `train_model`) and does not train anything; running the file with `--help`
prints its usage.

| Script | What it does |
| --- | --- |
| [`eval_noise.py`](eval_noise.py) | R² under Gaussian input noise (`score_result_noise`) |
| [`eval_adv.py`](eval_adv.py) | R² under a 10-step PGD attack (`score_result_adv`) |
| [`eval_robustness_perich.py`](eval_robustness_perich.py), [`eval_robustness_perich_multi.py`](eval_robustness_perich_multi.py) | Noise and PGD on a Perich model (Fig. 5) |
| [`eval_details_perich.py`](eval_details_perich.py) | Per-session scores |
| [`eval_embeddings.py`](eval_embeddings.py), [`eval_plot_embeddings.py`](eval_plot_embeddings.py) | Per-session embeddings; plot-ready payload |
| [`eval_consistency.py`](eval_consistency.py) | Embedding consistency across sessions |
| [`eval_pre_lm_language.py`](eval_pre_lm_language.py) | Pre-LM CER / PER and WER of a language model (greedy CTC decoding) |
| [`eval_post_lm_language.py`](eval_post_lm_language.py) | Post-LM scores of a saved language run (needs Docker) |

## Beyond the paper: rat hippocampus

Rat hippocampus scripts; they match no figure or table.

| Script | What it is |
| --- | --- |
| [`hippocampus_acorn.py`](hippocampus_acorn.py), [`hippocampus_acorn_no_clb.py`](hippocampus_acorn_no_clb.py), [`hippocampus_acorn_selfsup.py`](hippocampus_acorn_selfsup.py) | Single-dataset ACORN (supervised; variant of the first; self-supervised) |
| [`hippocampus_cebra.py`](hippocampus_cebra.py), [`hippocampus_cebra_selfsup.py`](hippocampus_cebra_selfsup.py), [`hippocampus_cebra_embedding.py`](hippocampus_cebra_embedding.py) | CEBRA (supervised; self-supervised; embeddings only) |
| [`hippocampus_acorn_multi.py`](hippocampus_acorn_multi.py), [`hippocampus_acorn_multi_no_clb.py`](hippocampus_acorn_multi_no_clb.py), [`hippocampus_acorn_multi_clb.py`](hippocampus_acorn_multi_clb.py) | ACORN-Multi on the four rats (the second and third are variants of the first) |
| [`hippocampus_acorn_multi_selfsup.py`](hippocampus_acorn_multi_selfsup.py), [`hippocampus_acorn_multi_selfsup_no_clb.py`](hippocampus_acorn_multi_selfsup_no_clb.py) | Self-supervised ACORN-Multi (the second is a variant of the first) |
| [`hippocampus_acorn_multi_full_session.py`](hippocampus_acorn_multi_full_session.py), [`hippocampus_acorn_multi_selfsup_full_session.py`](hippocampus_acorn_multi_selfsup_full_session.py) | The same on the full trajectories |
| [`hippocampus_acorn_matched.py`](hippocampus_acorn_matched.py), [`hippocampus_acorn_matched_clb.py`](hippocampus_acorn_matched_clb.py) | Single-dataset ACORN with the ACORN-Multi settings (the second is a variant of the first) |
| [`eval_robustness_hippocampus.py`](eval_robustness_hippocampus.py), [`eval_robustness_hippocampus_multi.py`](eval_robustness_hippocampus_multi.py), [`eval_details_hippocampus.py`](eval_details_hippocampus.py), [`eval_embeddings_hippocampus.py`](eval_embeddings_hippocampus.py) | Evaluation helpers for the hippocampus models |

## Saving runs

`train_model` never writes files. Pass `--output-dir DIR` to a training script to write the run
(checkpoint, metrics, plot data) with `acorn.io.save_run`; [`save_run.py`](save_run.py) is a thin
shim over it, and [`_common.py`](_common.py) holds the shared settings and the command-line
options of all scripts. Load a run with `acorn.io.load_run` and plot it with `acorn.viz`: see
[Save, load and share runs](../docs/guides/save-and-share-runs.md).
