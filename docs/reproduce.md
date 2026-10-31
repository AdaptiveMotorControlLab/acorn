# Reproduce the paper

Each experiment in the paper has an id, and one command trains it at its full schedule. Names follow the paper: ACORN, ACORN-Multi, ACORN-RN and CEBRA.

```bash
# the catalog, then one experiment's settings (no GPU or data needed)
python examples/reproduction/run.py list
python examples/reproduction/run.py run macaque-iwj-acorn --dry-run

# train and save a run (add --evaluate to re-score it right away)
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj

# re-score a saved run: clean, Gaussian noise, PGD
python examples/reproduction/run.py eval runs/iwj
```

Install ACORN from a clone first (see [Installation](start/installation.md)), and set `ACORN_DATA_DIR` (where datasets are downloaded) and `ACORN_DOWNLOAD_YES=1` (skip the confirmation prompt). `list`, `--help` and `--dry-run` need neither a GPU nor data. Language and macaque datasets need Dryad credentials: see [Data sources](guides/data-sources.md).

## Pick a figure

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Language decoding
:link: reproduce.html#language-decoding
:link-type: url

Figure 2, Table 12, Figures 7 to 9: NLP10, NLP21, Speech24 and Speech45.
:::

:::{grid-item-card} Zero-shot motor decoding
:link: reproduce.html#zero-shot-motor-decoding
:link-type: url

Figure 4, Table 13: CO-M, RT-M, IW-J and PG-P.
:::

:::{grid-item-card} Robustness on Perich
:link: reproduce.html#robustness-on-perich
:link-type: url

Figures 5 and 10, Tables 14 to 16: one session and all 111.
:::
::::

CEBRA is ACORN with the adversarial term off. ACORN-RN replaces the worst-case attack with random noise (Table 1).

### Language decoding

The Figure 3 sentences come from NLP21 and Speech45 after the language model.

```{list-table}
:class: acorn-experiments
:header-rows: 1
* - Dataset
  - ACORN
  - CEBRA
  - ACORN-RN
* - NLP10
  - `nlp10-acorn`
  - `nlp10-cebra`
  - `nlp10-acorn-rn`
* - NLP21
  - `nlp21-acorn`
  - `nlp21-cebra`
  - `nlp21-acorn-rn`
* - Speech24
  - `speech24-acorn`
  - `speech24-cebra`
  - `speech24-acorn-rn`
* - Speech45
  - `speech45-acorn`
  - `speech45-cebra`
  - `speech45-acorn-rn`
* - All four
  - `language-acorn-multi` (ACORN-Multi)
  - —
  - —
```

### Zero-shot motor decoding

```{list-table}
:class: acorn-experiments
:header-rows: 1
* - Dataset
  - ACORN
  - ACORN-RN
* - CO-M
  - `macaque-com-acorn`
  - `macaque-com-acorn-rn`
* - RT-M
  - `macaque-rtm-acorn`
  - `macaque-rtm-acorn-rn`
* - IW-J
  - `macaque-iwj-acorn`
  - `macaque-iwj-acorn-rn`
* - PG-P
  - `macaque-pgp-acorn`
  - `macaque-pgp-acorn-rn`
* - All four
  - `macaque-acorn-multi` (ACORN-Multi)
  - —
```

### Robustness on Perich

```{list-table}
:class: acorn-experiments
:header-rows: 1
* - Model
  - Supervised
  - Self-supervised (SSL)
* - ACORN
  - `perich-acorn`
  - `perich-acorn-selfsup`
* - CEBRA
  - `perich-cebra`
  - `perich-cebra-selfsup`
* - ACORN-Multi
  - `perich-acorn-multi`
  - `perich-acorn-multi-selfsup`
```

### Ablations

| Experiment | What it changes |
|---|---|
| `language-cebra-multi` | Language ACORN-Multi with the adversarial term off |
| `macaque-acorn-multi-rn` | Macaque ACORN-Multi with random noise instead of PGD |
| `perich-acorn-multi-supervised` | Perich ACORN-Multi with a clean decoder fit |
| `perich-acorn-multi-rn` | Perich ACORN-Multi with one-shot random noise |

The published baselines (ADAN, CycleGAN, FDA, CORP, Brain2Qwerty, POYOP, S5, LFADS, GPFA; see the [glossary](concepts/glossary.md)) enter the comparison through the numbers reported in the paper's tables. The headline results are collected in [Why ACORN](concepts/why-acorn.md#what-the-paper-reports).

## Seeds

Repeat `run` with one `--seed` per run. The seeds used for each family are in `PAPER_SEEDS` in `experiments.py`: language and Perich use seeds 0 to 4, the motor experiments use seeds 42 to 51. `run` uses each experiment's default seed unless `--seed` is given (`--dry-run` shows it).

```bash
for s in 0 1 2 3 4; do
  python examples/reproduction/run.py run nlp21-acorn --output-dir runs/nlp21_$s --seed $s
done
```

## Settings

Each experiment's settings are the constants in [`experiments.py`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/examples/reproduction/experiments.py); `--dry-run` prints them for one experiment. `--steps-scale 0.01` multiplies the step counts for a quick check, and the default 1.0 is the full schedule.

- Language (CTC): 20,000 encoder steps, batch size 16, 5-layer bidirectional GRU of 1,024 units, encoder learning rate 0.02; ACORN uses ε = 0.8 with style `channel`, CEBRA turns the adversarial term off, ACORN-RN uses Gaussian noise on the same ball.
- Motor (macaque): 30,000 encoder steps and 30,000 decoder steps, batch size 1024, Adam learning rate 0.02 decaying to 10%, encoder width 256, ε = 0.5 with style `channel`, PGD in the encoder and the decoder fit.
- Perich, one session (CO-C 1): batch size 2048, learning rate 3e-4, decoder 2,500 steps; 2,500 encoder steps for ACORN and 5,000 for CEBRA; ε = 0.5 with style `time_bin`.
- Perich, all 111 sessions: 40,000 encoder steps, batch size 2048, learning rate 1e-4, decoder 2,500 steps; ε = 0.5 with style `time_bin` (`oneshot` for the random-noise ablation).

## Evaluate a run

`run.py eval <run-dir>` re-scores a saved motor or Perich run without training, under three conditions: clean input, Gaussian noise (`--sigma`, default 0.75, mean of 20 draws) and a PGD attack (`--eps`, default 0.5, 10 steps, set with `--steps`). Choose conditions with `--conditions clean noise pgd`, or sweep attack budgets with `--attack-eps-grid 0.1 0.25 0.5`. Scores are printed and written to `robustness.json` in the run directory. Macaque runs are scored on the seen-day test set; the unseen days are reported at the end of training. `run --evaluate` does the same right after training.

Language runs report CER (PER for the speech datasets) at the end of training, so `--evaluate` does not apply to them; the post-LM scores come from `examples/eval_post_lm_language.py`.

## Other ways to run

- Quick scripts: one training script per experiment in [`examples/*.py`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/examples/README.md), for example `python examples/macaque_iwj_acorn.py --output-dir runs/iwj --seed 42`; they take `--output-dir` and `--seed`, and use short schedules for a fast first run.
- Demo notebooks: lighter walkthroughs with plots, for a first look at ACORN; see the [demo gallery](demos/index.md).

## Run time

The experiments are written for one GPU. The motor ones are the lightest, the language ones train a 5-layer GRU of 1,024 units for 20,000 steps, and language ACORN-Multi, which trains on all four datasets at once, is the largest ([demo notebook](demos/notebooks/demo_language_multi.ipynb)). The [demo gallery](demos/index.md) lists each notebook's own run-time estimate.

## Beyond the paper

The rat hippocampus scripts (`examples/hippocampus_*.py`) are supplementary and correspond to no figure or table of the paper. See [Motor datasets](guides/motor-datasets.md#beyond-the-paper-rat-hippocampus).
