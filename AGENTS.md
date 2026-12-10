# AGENTS.md

Welcome to ACORN. You're working on a clean, well-documented, well-tested research library with
results to be proud of. It trains neural decoders for brain-computer interfaces that keep working on new
recording days without recalibration, and it beats the strongest published methods at that on both language
and motor decoding. The code is organised around one entry point (`acorn.train_model`), a small set of
configs and a registry you can extend. Everything below helps you get productive quickly and keep the
qualities that make this repo strong.

## What ACORN does

ACORN (**A**dversarially **CO**ntrastive **R**obust **N**etwork) combines CEBRA-style contrastive learning
with adversarial training. While it trains, a PGD attack inside an ℓ2 ball of radius ε perturbs each
reference window, and the encoder must still embed it correctly. The embedding therefore keeps what is
stable across days and drops what is not. A decoder trained on earlier recording days then decodes later
days zero-shot. ACORN decodes movement, muscle activity and language (attempted handwriting and speech).

## Why this repo is a pleasure to work with

1. **Zero-shot decoding across days, no recalibration.** Parameters stay frozen on unseen days, which supply
   no new data, labels or updates.
   - Paper: motor R² over four macaque datasets is 0.572 (ACORN-Multi) and 0.527 (ACORN). That is more than
     double the 0.256 of CycleGAN, the best method that *does* recalibrate on every new day.
   - CO-M demo: mean unseen-day R² is 0.661, against −0.507 for the same model without adversarial training.
2. **State-of-the-art language decoding.** On NLP10, NLP21, Speech24 and Speech45, ACORN-Multi's error on
   all test days is 0.239, against 0.428 for CORP, the strongest published method. That is a 44% reduction.
   On unseen days alone it is 0.330 against 0.550.
3. **Robust to noise and adversarial attacks.** On the 111-session Perich benchmark, ACORN-Multi scores:

   | Condition | ACORN-Multi R² | CEBRA R² (about) |
   |---|---|---|
   | Clean | 0.751 | 0.65 |
   | Gaussian noise (σ = 0.75) | 0.716 | 0.35 |
   | 10-step PGD attack (ε = 0.5) | 0.597 | 0.16 |

4. **Effortless multi-dataset training (ACORN-Multi).** Pass several dataset keys and one shared encoder
   trains on all of them. Each source gets its own lightweight projection, so recordings with different
   neuron counts, from different subjects and tasks, train together. One model covers all 111 Perich
   sessions or all four language datasets, and it improves on single-dataset ACORN.
   `examples/notebooks/demo_hippocampus_fast.ipynb` showcases fast multi-session training and inference
   on four rats, with under a minute of training on an H200 and a compact score table.
5. **Both label types, one API.**
   - Time-bin-aligned targets (kinematics, EMG, position) use `TrainConfig`, a GRU decoder and an MSE loss.
   - Unaligned sequence targets (characters, phonemes) use `SequenceTrainConfig` with joint contrastive and
     CTC training.
   - Both share the same encoders, the same adversarial machinery and `acorn.train_model`.
6. **Small, fast models.** The encoder is a lightweight 1-D convolutional network with a 36-bin receptive
   field (`offset36`; an `offset10` variant ships too), followed by a compact GRU decoder. Inference is one
   forward pass with frozen weights, suitable for real-time use. Pretrained models load and run on CPU.
   `examples/notebooks/demo_nlp10_realtime.ipynb` showcases real-time decoding, where a pretrained model
   reads handwriting from a live stream with a latency of a few milliseconds per update on a GPU.
7. **Supervised or self-supervised.** Positives come from behaviour (`conditional="time_delta"`) or from time
   alone (`conditional="time"`), in which case the encoder never sees a label.
8. **Batteries included.**
   - One `pip install`; CEBRA comes from PyPI and the XDS loader is vendored.
   - Datasets download on first use from DANDI, Dryad and Figshare.
   - Pretrained packs load in one line (`acorn.load_pretrained("nlp21-acorn")`) with no data download.
   - Optional language-model rescoring lives in `acorn.lm`.
9. **Reproducible by design.** Every paper experiment is a named entry in `examples/reproduction/`, and the
   paper's figures are drawn by notebooks in `examples/figures/`. Demo notebooks are stored with their
   outputs. The test suite needs no datasets and no GPU, so you can verify every change locally.

## Orientation

```text
acorn/            installable package; public API re-exported from acorn/__init__.py (__all__)
  data/           dataset registry, downloads, loaders, splits (groups/: macaque, perich, hippo)
  models/         AcornEncoder, SessionInputLayer (projection), GRU / adversarial / random-noise decoders
  train/          TrainConfig, SequenceTrainConfig, AdvConfig, contrastive + adversarial trainers
  runners/        train_model: runs a config end to end
  eval/           R², CER/WER/PER, Gaussian-noise and PGD robustness, embedding consistency
  viz/            plots (extra: plot)
  io.py           save_run / load_run / load_checkpoint
  pretrained.py   load_pretrained (Hugging Face packs or a local folder)
  lm/             optional language-model rescoring (Docker)
  _vendor/        vendored XDS loader (own license; see THIRD_PARTY.md)
examples/
  notebooks/      demo notebooks, stored with outputs
  figures/        notebooks that draw the paper's figures (data from Hugging Face)
  reproduction/   run.py and the experiment registry (one id per paper experiment)
docs/             Sphinx + MyST site; concepts/ and guides/ are the deep references
tests/            unit tests; no datasets, no GPU
```

When you need depth, `docs/concepts/how-acorn-trains.md` explains the method and maps every paper setting to
its config field. `docs/guides/` covers datasets, customisation, evaluation and saving runs.

## Setup and checks

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
CUDA_VISIBLE_DEVICES="" pytest -q        # no datasets, no GPU
ruff check acorn tests examples
ruff format --check acorn tests examples # line length 100
mypy acorn
python -m sphinx -W -b html docs docs/_build/html   # needs the [docs] extra; warnings are errors
```

- `ACORN_DATA_DIR` chooses where datasets download (default `./data`).
- `assume_yes=True` or `ACORN_DOWNLOAD_YES=1` downloads without prompting.
- Dryad datasets need free API credentials (`docs/guides/data-sources.md`).

## Using ACORN

**Time-binned targets (movement, EMG, position):**

```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["co_m"],                  # several keys => ACORN-Multi
    n_batch=2500, n_decoder_batches=2500,
    enc_optimizer="Adam", enc_lr=0.02, enc_lr_decay=0.1, enc_grad_clip=5.0, batch_size=1024,
    clb=True, decoder_keep_best=True,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),   # enabled=False gives CEBRA
    seed=0, assume_yes=True,
)
result = acorn.train_model(cfg)
m = result.metrics["per_dataset"]["co_m"]
print(m["r2_seen_test"], m["r2_mean_unseen"])   # r2_mean_unseen is the headline number
```

**Sequence targets (handwriting, speech):**

```python
cfg = acorn.SequenceTrainConfig(dataset_keys=["nlp21"], adv=acorn.AdvConfig(eps=0.8), assume_yes=True)
result = acorn.train_model(cfg)
result = acorn.load_pretrained("nlp21-acorn")   # or skip training entirely
```

**ACORN-Multi:**
- Pass several keys, for example `["co_m", "rt_m", "iw_j", "pg_p"]`.
- For all Perich sessions, pass `[k for k in acorn.list_datasets() if k.startswith("perich_")]`, with
  `hidden_dim=512` and `AdvConfig(style="time_bin")` as in the paper.

**Robustness:** `acorn.eval.evaluate_robustness(result, key)` returns `{"clean", "gaussian", "pgd"}` with the
paper settings (σ = 0.75; ε = 0.5, 10 steps). When you call `l2_attack_eval` directly, pass `epsilon`
explicitly.

**Save and share:** `acorn.save_run(result, "runs/x")` and `acorn.load_run("runs/x")`.

**Paper experiments:** `python examples/reproduction/run.py list | run <id> | eval <run-dir> | lm <run-dir>`.
Add `--seed` to repeat a run with another seed.

**Discover what exists:** `acorn.list_datasets()` and `acorn.list_recipes()`.
- Motor recipes: `offset36_gru` (default), `offset36_gru_ets`, `offset36_cebra`, `offset10_gru`.
- Language recipes: `offset36_ctc` (default), `offset10_ctc`.

## Working conventions

- **Build on the public API.** `examples/` and the docs import from `acorn`, `acorn.eval` and `acorn.io`;
  keep it that way.
- **Keep tests fast and self-contained.** Every test runs with `CUDA_VISIBLE_DEVICES=""`, with no network
  and no downloads; use small synthetic arrays.
- **Keep unseen days unseen.** Unseen-day data and labels never enter training or checkpoint selection.
  Report the unseen-day score (`r2_mean_unseen`, or unseen-day error for language) next to the seen-day
  score.
- **Report both robustness tests.** Gaussian noise and PGD measure different things.
- **Preserve the paper settings.** The published numbers use ε = 0.8 (language) or 0.5 (macaque, Perich),
  10 PGD steps, temperature 0.4, embedding dimension 64 and the notebook configs. Make any departure explicit
  in the config.
- **Seed every run.** Pass `seed=` (or call `acorn.set_seed`). Compare variants on the same seed, and use
  several seeds before reading meaning into a small difference.
- **Extend through the registries.**
  - New datasets: `DatasetSpec` or `SequenceDatasetSpec` (`docs/guides/bring-your-own-data.md`).
  - New models or trainers: `acorn.register_recipe` or `acorn.register_sequence_recipe`
    (`docs/guides/customize-the-model.md`).
- **Vendored code.** Record any change under `acorn/_vendor/` in `THIRD_PARTY.md`; that code keeps its own
  license.
- **CEBRA.** CEBRA is the PyPI `cebra` dependency; do not vendor or patch it. Put ACORN-specific
  extensions in `acorn/train/cebra_ext.py` as subclasses of the released API.
- **Style.** Ruff lint and format, line length 100, Python 3.11+. `pre-commit install` runs Ruff on each
  commit. Note user-visible changes in `CHANGELOG.md`.
- **Notebooks.** They are stored with outputs and the docs build does not execute them. If you change
  behaviour that a notebook shows, rerun the notebook rather than editing its outputs.
