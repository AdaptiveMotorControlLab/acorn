# Reproduce the paper

This page maps every figure and table of the paper to the scripts in the repository's [`examples/`](https://github.com/AdaptiveMotorControlLab/acorn/tree/main/examples) folder, with the settings each script uses next to the paper's (last two columns).

:::{important}
**Each script in `examples/` runs the pipeline of one paper experiment (data, model, training objective and evaluation), but some train for fewer steps, or with another encoder width, learning rate or batch size, than the paper's Methods.** The table below puts what each script uses next to the paper's value, and [Match the paper's settings](#match-the-papers-settings) says what to change. The language scripts already use the paper's step count, batch size, learning rate and ε. **Most [demo notebooks](demos/index.md) are lighter still** (fewer steps, fewer sessions, smaller models, one seed), so their scores differ from the paper's, and not every demo fits a free Colab GPU (the [gallery](demos/index.md) says which). To reproduce a paper number, run a script with the paper's settings, not a notebook.
:::

## How to run a script

Install ACORN from a clone (see [Installation](start/installation.md)), then:

```bash
export ACORN_DATA_DIR=/path/to/data     # where datasets are downloaded
export ACORN_DOWNLOAD_YES=1             # do not wait for a confirmation prompt
python examples/macaque_iwj_acorn.py --output-dir runs/iw_j --seed 42
```

Every training script accepts `--output-dir` (write the run with [`save_run`](guides/save-and-share-runs.md)) and `--seed`. The paper averages over **five training seeds**; run each script with five seeds to match. Language datasets need Dryad credentials: see [Data sources](guides/data-sources.md).

## Figures and tables

Scripts are named `<dataset>_<model>[_<variant>].py`; see the [examples catalog](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/examples/README.md) for the naming scheme and the variants.

| Paper item | What it shows | Scripts | What the scripts use | Paper (Methods) |
|---|---|---|---|---|
| Figure 1 | Method overview and handwriting results | schematic; panels E to H come from the NLP10 and NLP21 runs below | n/a | n/a |
| Figure 2, Table 12, Figures 7 to 9 | Language decoding on NLP10, NLP21, Speech24, Speech45; pre-LM and post-LM error, seen and unseen days | ACORN: `nlp10_acorn.py`, `nlp21_acorn.py`, `speech24_acorn.py`, `speech45_acorn.py`. CEBRA: `nlp10_cebra.py`, `nlp21_cebra.py`, `speech24_cebra.py`, `speech45_cebra.py`. ACORN-Multi: `language_acorn_multi.py` (CEBRA ablation: `language_cebra_multi.py`). Pre-LM: `eval_pre_lm_language.py`. Post-LM: `eval_post_lm_language.py` | ε = 0.8, style `channel`, 20,000 steps, batch size 16, 5-layer bidirectional GRU of 1,024 units, encoder learning rate 0.02. The CEBRA scripts are identical with the adversarial term off; the ACORN-Multi scripts use the same values, trained jointly on the four datasets | The same: 20,000 steps, batch size 16, 5-layer GRU of 1,024 units, encoder width 256, learning rate 0.02, ε = 0.8 |
| Figure 3 | Example decoded sentences, ACORN against CORP | The NLP21 and Speech45 runs above, then `eval_post_lm_language.py` for the per-sentence post-LM output | as above | as above |
| Figure 4, Table 13 | Zero-shot motor decoding on CO-M, RT-M, IW-J, PG-P | ACORN: `macaque_com_acorn.py`, `macaque_rtm_acorn.py`, `macaque_iwj_acorn.py`, `macaque_pgp_acorn.py`. ACORN-Multi: `macaque_acorn_multi.py` | ε = 0.5, style `channel`, batch size 1024, Adam learning rate 0.02 (decaying to 10%), 36-bin receptive field, spike z-score on. Single-dataset scripts: 2,500 encoder steps and 2,500 decoder steps. `macaque_acorn_multi.py`: 10,000 encoder steps (shared by the four datasets) and 2,500 decoder steps | **20,000 encoder steps** (the scripts use 2,500, or 10,000 for ACORN-Multi); encoder width 256, learning rate 0.02, ε = 0.5 and batches of 1024 as in the scripts. Decoder steps: see the paper's Methods |
| Figure 5, Figure 10, Perich tables | Robustness to Gaussian noise and PGD attack on 111 Perich sessions | Supervised: ACORN `perich_acorn.py`, CEBRA `perich_cebra.py`, ACORN-Multi `perich_acorn_multi.py`. Self-supervised: ACORN `perich_acorn_selfsup.py`, CEBRA `perich_cebra_selfsup.py`, ACORN-Multi `perich_acorn_multi_selfsup.py`. Evaluation: `eval_robustness_perich.py`, `eval_robustness_perich_multi.py`, `eval_noise.py`, `eval_adv.py` | ε = 0.5, style `time_bin`; test-time noise σ = 0.75 (grid 0 to 1) and attack ε = 0.5 with 10 steps. Training schedules differ by script: see the table below | **40,000 steps**, encoder width 512, learning rate 1e-4, contrastive batches of 1024, ε = 0.5 (the scripts' values are in the table below); test-time noise σ = 0.75 and 10-step attack at ε = 0.5, as in the scripts |
| ACORN-RN control | Random noise instead of a worst-case attack | Same scripts with `AdvConfig(style="oneshot")`; for Perich see `perich_acorn_rn_multi.py` | as the corresponding ACORN script; `perich_acorn_rn_multi.py` uses one-shot noise ε = 0.5, 40,000 encoder and 2,500 decoder steps, batch size 2048, learning rate 1e-4, encoder width 512 | As the Perich row above, except the batch size (2048 here, against 1024 in the Methods): this script already uses the 40,000 steps, width 512 and learning rate 1e-4 |
| Embedding consistency | Similarity of embeddings across sessions | `eval_consistency.py` | 3,000 points | See the paper's Methods |

The recalibration baselines of Figure 4 (ADAN, CycleGAN, FDA) and the other published baselines (CORP, Brain2Qwerty, POYOP, S5, LFADS, GPFA) are not reimplemented in this repository; their numbers come from the paper's tables.

### Perich training settings by script

The single-session Perich scripts train one session (CO-C 1); the ACORN-Multi scripts train all 111 sessions together.

| Script | Encoder steps | Decoder steps | Other settings |
|---|---|---|---|
| `perich_acorn.py` (ACORN) | 2,500 | 2,500 | Batch size 2048, learning rate 3e-4, encoder width 512, supervised |
| `perich_cebra.py` (CEBRA) | 5,000 | 2,500 | As above, adversarial term off, MLP decoder |
| `perich_acorn_multi.py` (ACORN-Multi) | 10,000 | 2,500 | The macaque settings: batch size 1024, learning rate 0.02, encoder width 256, supervised |
| `perich_acorn_selfsup.py` (ACORN) | 2,500 | 2,500 | Self-supervised, batch size 2048, learning rate 3e-4, encoder width 64 |
| `perich_cebra_selfsup.py` (CEBRA) | 5,000 | 2,500 | Self-supervised, batch size 2048, learning rate 3e-4, encoder width 512, MLP decoder |
| `perich_acorn_multi_selfsup.py` (ACORN-Multi) | 40,000 | 2,500 | Self-supervised, batch size 2048, learning rate 1e-4, encoder width 64 |

The paper's Methods give one Perich setting: 40,000 steps, encoder width 512, learning rate 1e-4, contrastive batches of 1024. Of the scripts above, only `perich_acorn_multi_selfsup.py` already uses 40,000 steps and that learning rate, and only `perich_acorn_multi.py` uses batches of 1024 (the other five use 2048). The self-supervised scripts set their own encoder widths (64 for ACORN, 512 for CEBRA); the Methods give no separate self-supervised width.

### Match the paper's settings

Each script writes its settings in the open, in a `TrainConfig` (or, for `perich_acorn_multi.py` and the macaque scripts, in a shared dictionary of [`examples/_common.py`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/examples/_common.py)). The only command-line flags are `--output-dir` and `--seed`, so to match the paper, edit the script and run it:

| Script | Change to match the paper's Methods |
|---|---|
| `macaque_com_acorn.py`, `macaque_rtm_acorn.py`, `macaque_iwj_acorn.py`, `macaque_pgp_acorn.py` | `n_batch=20000` (2,500 now) |
| `macaque_acorn_multi.py` | `n_batch=20000` (10,000 now) |
| `perich_acorn.py`, `perich_cebra.py` | `n_batch=40000` (2,500 and 5,000 now), `enc_lr=1e-4` (3e-4 now) and `batch_size=1024` (2048 now); the width is already 512. To run a session other than CO-C 1, change `dataset_keys` (all 111 keys are `PERICH_KEYS` in `_common.py`) |
| `perich_acorn_multi.py` | `n_batch=40000` (10,000 now); in `PERICH_TRAIN_KW` of `_common.py`, `hidden_dim=512` (256 now) and `enc_lr=1e-4` (0.02 now). The same dictionary feeds `perich_acorn_matched.py` and `perich_acorn_matched_rt_m.py` |
| `perich_acorn_selfsup.py`, `perich_cebra_selfsup.py`, `perich_acorn_multi_selfsup.py` | `batch_size=1024` (2048 now). The first two also need `n_batch=40000` (2,500 and 5,000 now) and `enc_lr=1e-4` (3e-4 now); the encoder width is set per script (see above) |
| `perich_acorn_rn_multi.py` | `batch_size=1024` (2048 now); the steps, width and learning rate already match |
| Language scripts | Nothing: they already use the paper's values |

For **five seeds**, run each script five times with a different `--seed`, for example `for s in 1 2 3 4 5; do python examples/macaque_iwj_acorn.py --output-dir runs/iwj_$s --seed $s; done`. For the noise and attack scores of a Perich model, call the helper `robustness_perich(result, x_by_key, y_by_key)` from [`examples/eval_robustness_perich.py`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/examples/eval_robustness_perich.py) on the trained result (`eval_robustness_perich_multi.py` for ACORN-Multi); it is a function, not a script that trains.

## Run time

The scripts are written for one GPU, and their cost varies a lot. The single-dataset macaque scripts are the lightest: they use the same step counts as the [IW-J demo](demos/notebooks/demo_macaque_iwj.ipynb), which that notebook estimates at about 40 minutes in all on a free Colab GPU (training ACORN and the Baseline, evaluation and plots). At the paper's 20,000 steps they train eight times as many encoder steps, and at 40,000 steps most Perich scripts train 4 to 16 times as many as they do now. The language scripts train for 20,000 steps with a 5-layer bidirectional GRU of 1,024 units. The language ACORN-Multi script is the heaviest: its [demo notebook](demos/notebooks/demo_language_multi.ipynb) uses the same model and schedule and estimates many hours on a data-centre GPU (about half a day to a day, extrapolated and not timed), about 20 GB of downloads and about 20 GB of RAM. The [demo gallery](demos/index.md) lists each notebook's own run-time estimate.

## Beyond the paper

The rat hippocampus scripts (`examples/hippocampus_*.py`) are supplementary and correspond to no figure or table of the paper. See [Motor datasets](guides/motor-datasets.md#beyond-the-paper-rat-hippocampus).
