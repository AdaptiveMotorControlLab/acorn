# Examples: training scripts and evaluation helpers

This folder holds one training script per experiment of the paper (*Robust neural embeddings enable
recalibration-free neural decoders*) and the variants around it. Each script runs the experiment's
pipeline, but some train for fewer steps than the paper's Methods (see below).

| Where | What it is | Settings | Cost |
| --- | --- | --- | --- |
| [`notebooks/`](notebooks/README.md) | Nine demo notebooks: walkthroughs with plots, saved with their outputs. Seven run on a free Colab GPU or on a GPU of your own (two of them are slow on a free one). `demo_language_multi` needs a data-centre GPU for many hours, and `demo_nlp21_lm` needs Docker and about 64 GiB of RAM, so it runs only on your own machine. | Lighter than the paper: fewer steps or sessions, smaller models, one seed instead of five. The exceptions are `demo_language_multi` (the paper's model and schedule), `demo_nlp21_lm` (it trains nothing; it loads released models) and the two hippocampus demos (no paper counterpart). | From about 10 minutes to about 2 hours on one GPU, except `demo_language_multi` (many hours). Each notebook's Requirements table has the details. |
| `examples/*.py` (this folder) | One training script per paper experiment | The paper's pipeline. The language scripts use the full language training schedule; the macaque and most Perich scripts train for fewer steps than the paper's Methods (macaque: 2,500 or 10,000 against 20,000; Perich: 2,500 to 10,000 against 40,000), and some Perich scripts also differ in width, learning rate or batch size, so edit them to match: see [Reproduce the paper](../docs/reproduce.md) | Tens of minutes to many GPU hours per script |

Start with a demo notebook if you want to see ACORN work; use the scripts to run the paper's pipeline or a variant (for the paper experiments at their full training schedules, use `reproduction/`, as the section below says). Most demos use lighter settings so that they finish quickly; the "Lighter settings" note at the top of each notebook lists them. The [Reproduce the paper](../docs/reproduce.md) page of the docs maps every paper figure and table to its experiment ids.

## Paper experiments

To run a paper experiment at its full training schedule, use [`reproduction/`](reproduction/README.md) instead of editing a script: `python examples/reproduction/run.py list` prints one entry per experiment (named as in the paper, for example `nlp21-acorn` or `macaque-iwj-acorn`), `run <id>` trains it and `eval <run-dir>` re-scores a saved run. The scripts in this folder stay as they are, as quick entry points and variants. The [Reproduce the paper](../docs/reproduce.md) page maps each figure and table to its experiment ids.

## Naming

Training scripts are named `<dataset>_<model>[_<variant>].py`.

- **Dataset**: `macaque` (the four macaque motor datasets together), `macaque_iwj`,
  `macaque_com`, `macaque_rtm`, `macaque_pgp` (IW-J, CO-M, RT-M, PG-P), `perich` (the 111-session
  Perich dataset), `nlp10`, `nlp21`, `speech24`, `speech45`, `language` (all four language
  datasets together) and `hippocampus` (beyond the paper).
- **Model**: `acorn`, `acorn_multi` (one model trained jointly on several datasets), `cebra`
  (ACORN with the adversarial term removed, the paper's CEBRA), `acorn_rn` (ACORN-RN, random noise
  in place of the worst-case perturbation).
- **Variant**: `selfsup` (self-supervised, time-contrastive encoder; the default is supervised,
  behavior-guided), `zscore` / `no_zscore` (spike z-score on or off; off is the library default),
  `matched` (single-dataset ACORN trained with the ACORN-Multi settings), `full_session`,
  `defaults` (library defaults, not a paper experiment).
- **Evaluation scripts** are named `eval_<what>[_<dataset>].py`.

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
`--seed` (default 42; the paper averages over five seeds). Language datasets need Dryad
credentials, see [Data sources](../docs/guides/data-sources.md). The settings that the scripts
use are in the scripts themselves; the library defaults of `TrainConfig` are different.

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

For the full training schedules, use the experiments in [`reproduction/`](reproduction/README.md); the
[Reproduce the paper](../docs/reproduce.md) page maps each item to its experiment ids. The single-dataset Perich scripts train one session (CO-C 1); edit
`dataset_keys` to run the others of the 111 sessions. A script for the macaque CEBRA baseline does not exist: set
`AdvConfig(enabled=False)` in the ACORN script. The recalibration and published baselines (ADAN,
CycleGAN, FDA, CORP, Brain2Qwerty, POYOP, S5, LFADS, GPFA, GRU, GRU-ADV) enter the
comparison through the numbers reported in the paper's tables.

## Ablations and variants

| Script | What it is |
| --- | --- |
| [`perich_acorn_multi_no_zscore.py`](perich_acorn_multi_no_zscore.py) | ACORN-Multi on Perich without spike z-score (and with the 40,000-step Perich schedule) |
| [`perich_acorn_multi_supervised.py`](perich_acorn_multi_supervised.py) | Supervised ACORN-Multi on Perich, decoder fitted on clean embeddings, 40,000 steps |
| [`perich_acorn_no_zscore.py`](perich_acorn_no_zscore.py) | Same code as `perich_acorn.py` (z-score is already off) |
| [`perich_acorn_matched.py`](perich_acorn_matched.py), [`perich_acorn_matched_no_zscore.py`](perich_acorn_matched_no_zscore.py) | Single-session ACORN (CO-C 1) with the ACORN-Multi settings (only the dataset and the step count differ); compare with [`compare_runs.py`](compare_runs.py) |
| [`perich_acorn_matched_rt_m.py`](perich_acorn_matched_rt_m.py), [`perich_acorn_matched_rt_m_no_zscore.py`](perich_acorn_matched_rt_m_no_zscore.py) | The same on RT-M session 3, the session of the demo notebook `demo_perich_single` |
| [`macaque_iwj_acorn_defaults.py`](macaque_iwj_acorn_defaults.py) | ACORN on IW-J with the library defaults: the shortest end-to-end run, not a reproduction |
| [`compare_runs.py`](compare_runs.py) | Writes a CSV table comparing two saved runs |

To get another variant, copy a script and edit its `TrainConfig`: `adv=AdvConfig(enabled=False)`
removes the adversarial term (CEBRA), `AdvConfig(style="oneshot")` gives ACORN-RN,
`conditional="time"` makes the encoder self-supervised, and `zscore=True` turns spike z-score on.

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

The rat hippocampus data (CEBRA's classic benchmark) is **not** in the paper. These scripts are
supplementary and match no figure or table.

| Script | What it is |
| --- | --- |
| [`hippocampus_acorn.py`](hippocampus_acorn.py), [`hippocampus_acorn_no_zscore.py`](hippocampus_acorn_no_zscore.py), [`hippocampus_acorn_selfsup.py`](hippocampus_acorn_selfsup.py) | Single-dataset ACORN (supervised, no z-score; identical to the first; self-supervised) |
| [`hippocampus_cebra.py`](hippocampus_cebra.py), [`hippocampus_cebra_selfsup.py`](hippocampus_cebra_selfsup.py), [`hippocampus_cebra_embedding.py`](hippocampus_cebra_embedding.py) | CEBRA (supervised; self-supervised; embeddings only) |
| [`hippocampus_acorn_multi.py`](hippocampus_acorn_multi.py), [`hippocampus_acorn_multi_no_zscore.py`](hippocampus_acorn_multi_no_zscore.py), [`hippocampus_acorn_multi_zscore.py`](hippocampus_acorn_multi_zscore.py) | ACORN-Multi on the four rats (z-score off by default; the second is identical to the first; z-score on) |
| [`hippocampus_acorn_multi_selfsup.py`](hippocampus_acorn_multi_selfsup.py), [`hippocampus_acorn_multi_selfsup_no_zscore.py`](hippocampus_acorn_multi_selfsup_no_zscore.py) | Self-supervised ACORN-Multi, with and without z-score |
| [`hippocampus_acorn_multi_full_session.py`](hippocampus_acorn_multi_full_session.py), [`hippocampus_acorn_multi_selfsup_full_session.py`](hippocampus_acorn_multi_selfsup_full_session.py) | The same on the full trajectories |
| [`hippocampus_acorn_matched.py`](hippocampus_acorn_matched.py), [`hippocampus_acorn_matched_zscore.py`](hippocampus_acorn_matched_zscore.py) | Single-dataset ACORN with the ACORN-Multi settings |
| [`eval_robustness_hippocampus.py`](eval_robustness_hippocampus.py), [`eval_robustness_hippocampus_multi.py`](eval_robustness_hippocampus_multi.py), [`eval_details_hippocampus.py`](eval_details_hippocampus.py), [`eval_embeddings_hippocampus.py`](eval_embeddings_hippocampus.py) | Evaluation helpers for the hippocampus models |

## Saving runs

`train_model` never writes files. Pass `--output-dir DIR` to a training script to write the run
(checkpoint, metrics, plot data) with `acorn.io.save_run`; [`save_run.py`](save_run.py) is a thin
shim over it, and [`_common.py`](_common.py) holds the shared settings and the command-line
options of all scripts. Load a run with `acorn.io.load_run` and plot it with `acorn.viz`: see
[Save, load and share runs](../docs/guides/save-and-share-runs.md).
