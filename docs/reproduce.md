# Reproduce the paper

Each experiment in the paper has an id, and one command trains it at its full schedule. Names follow the paper: ACORN, ACORN-Multi and ACORN-RN.

```bash
# the catalog, then one experiment's settings (no GPU or data needed)
python examples/reproduction/run.py list
python examples/reproduction/run.py run macaque-iwj-acorn --dry-run

# train and save a run (add --evaluate to re-score it right away)
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj

# re-score a saved run: clean, Gaussian noise, PGD
python examples/reproduction/run.py eval runs/iwj

# language runs: post-LM scores (needs Docker)
python examples/reproduction/run.py lm runs/nlp21
```

Install ACORN from a clone first (see [Installation](start/installation.md)), and set `ACORN_DATA_DIR` (where datasets are downloaded) and `ACORN_DOWNLOAD_YES=1` (skip the confirmation prompt). `list`, `--help` and `--dry-run` need neither a GPU nor data. Language and macaque datasets need Dryad credentials: see [Data sources](guides/data-sources.md).

## Pick a figure

The figures themselves are on the [Figures](figures/index.md) page.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Language decoding
:link: reproduce.html#language-decoding
:link-type: url

Language decoding error and per-sentence error after the language model: NLP10, NLP21, Speech24 and Speech45.
:::

:::{grid-item-card} Zero-shot motor decoding
:link: reproduce.html#zero-shot-motor-decoding
:link-type: url

Zero-shot motor decoding: CO-M, RT-M, IW-J and PG-P.
:::

:::{grid-item-card} Robustness on Perich
:link: reproduce.html#robustness-on-perich
:link-type: url

Perich robustness and the noise-strength and attack-strength sweeps: one session and all 111.
:::
::::

ACORN-RN replaces the worst-case attack with random noise (the ACORN-RN ablation). The 10-bin encoder replaces the 36-bin receptive field (the 10-bin encoder ablation).

### Language decoding

Run the experiment, then `run.py lm <run-dir>` for the post-LM scores. The example decoded sentences come from NLP21 and Speech45 after the language model.

```{list-table}
:class: acorn-experiments
:header-rows: 1
* - Dataset
  - ACORN
  - ACORN-RN
  - 10-bin encoder
* - NLP10
  - `nlp10-acorn`
  - `nlp10-acorn-rn`
  - `nlp10-acorn-offset10`
* - NLP21
  - `nlp21-acorn`
  - `nlp21-acorn-rn`
  - `nlp21-acorn-offset10`
* - Speech24
  - `speech24-acorn`
  - `speech24-acorn-rn`
  - `speech24-acorn-offset10`
* - Speech45
  - `speech45-acorn`
  - `speech45-acorn-rn`
  - `speech45-acorn-offset10`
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
  - 10-bin encoder
* - CO-M
  - `macaque-com-acorn`
  - `macaque-com-acorn-rn`
  - `macaque-com-acorn-offset10`
* - RT-M
  - `macaque-rtm-acorn`
  - `macaque-rtm-acorn-rn`
  - `macaque-rtm-acorn-offset10`
* - IW-J
  - `macaque-iwj-acorn`
  - `macaque-iwj-acorn-rn`
  - `macaque-iwj-acorn-offset10`
* - PG-P
  - `macaque-pgp-acorn`
  - `macaque-pgp-acorn-rn`
  - `macaque-pgp-acorn-offset10`
* - All four
  - `macaque-acorn-multi` (ACORN-Multi)
  - —
  - —
```

### Robustness on Perich

Score a run with `--evaluate` or `run.py eval <run-dir>`.

The paper reports single-session ACORN and ACORN (SSL) on each of the 111 Perich sessions. The single-session experiments train on CO-C 1 by default; `--session KEY` picks another, and `list --sessions` prints the keys, one per line.

```bash
for s in $(python examples/reproduction/run.py list --sessions); do
  python examples/reproduction/run.py run perich-acorn --session "$s" \
    --output-dir "runs/perich-acorn/$s" --evaluate
done
```

Use `perich-acorn-selfsup` for ACORN (SSL). The tables average 5 runs per session, so repeat with `--seed` (see [Seeds](#seeds)).

```{list-table}
:class: acorn-experiments
:header-rows: 1
* - Model
  - Supervised
  - Self-supervised (SSL)
* - ACORN
  - `perich-acorn`
  - `perich-acorn-selfsup`
* - ACORN-Multi
  - `perich-acorn-multi`
  - `perich-acorn-multi-selfsup`
```

The published baselines (ADAN, CycleGAN, FDA, CORP, Brain2Qwerty, POYOP, S5, LFADS, GPFA; see the [glossary](concepts/glossary.md)) enter the comparison through the numbers reported in the paper's tables. The headline results are collected in [Why ACORN](concepts/why-acorn.md#what-the-paper-reports).

## Seeds

Each experiment has a default seed, and `--seed` overrides it (`--dry-run` shows the one in use). Repeat `run` with one `--seed` per run.

```bash
for s in 0 1 2 3 4; do
  python examples/reproduction/run.py run nlp21-acorn --output-dir runs/nlp21_$s --seed $s
done
```

## Settings

Each experiment's settings are the constants in the registry, [`experiments/`](https://github.com/AdaptiveMotorControlLab/acorn/tree/main/examples/reproduction/experiments); `--dry-run` prints them for one experiment. `--steps-scale 0.01` multiplies the step counts for a quick check, and the default 1.0 is the full schedule.

- Language (CTC): 20,000 encoder steps, batch size 16, 5-layer bidirectional GRU of 1,024 units, encoder learning rate 0.02; ACORN uses ε = 0.8 with style `channel`, ACORN-RN uses Gaussian noise on the same ball.
- Motor (macaque): 30,000 encoder steps and 30,000 decoder steps, batch size 1024, Adam learning rate 0.02 decaying to 10%, encoder width 256, ε = 0.5 with style `channel`, PGD in the encoder and the decoder fit.
- Perich, one session (CO-C 1 unless `--session` picks another): batch size 2048, learning rate 3e-4, decoder 2,500 steps; 2,500 encoder steps; ε = 0.5 with style `time_bin`.
- Perich, all 111 sessions: 40,000 encoder steps, batch size 2048, learning rate 1e-4, decoder 2,500 steps; ε = 0.5 with style `time_bin`.

## Evaluate a run

`run.py eval <run-dir>` scores a saved time-bin run (Perich) without training, under three conditions: clean input, Gaussian noise (`--sigma`, default 0.75, mean of 20 draws) and a PGD attack (`--eps`, default 0.5, 10 steps, set with `--steps`). Choose conditions with `--conditions clean noise pgd`, or sweep attack budgets with `--attack-eps-grid 0.1 0.25 0.5`. Scores are printed and written to `robustness.json` in the run directory. `run --evaluate` does the same right after training.

Macaque runs report their seen-day and unseen-day scores at the end of training. Language runs report CER (PER for the speech datasets) the same way; `run.py lm <run-dir>` rescores a saved language run with the language model (needs Docker) and prints the pre-LM and post-LM CER and WER.

## Demo notebooks

The demo notebooks are lighter walkthroughs with plots, for a first look at ACORN; see the [demo gallery](demos/index.md).

## Run time

The experiments are written for one GPU. The motor ones are the lightest, the language ones train a 5-layer GRU of 1,024 units, and language ACORN-Multi, which trains on all four datasets at once, is the largest ([demo notebook](demos/notebooks/demo_language_multi.ipynb)). The [demo gallery](demos/index.md) lists each notebook's own run-time estimate.
