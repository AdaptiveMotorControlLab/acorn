<div align="center">

<h1><img src="docs/_static/brand/acorn-wordmark-readme.png" alt="ACORN" width="720"></h1>

### Robust neural embeddings enable recalibration-free neural decoders

[![Docs](https://img.shields.io/badge/docs-online-b0703c?logo=githubpages&labelColor=6b3d1f&logoColor=white)](https://adaptivemotorcontrollab.github.io/acorn/)
[![Open in Colab](https://img.shields.io/badge/Colab-open%20a%20demo-b0703c?logo=googlecolab&labelColor=6b3d1f&logoColor=white)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_com.ipynb)
[![Python 3.11+](https://img.shields.io/badge/python-%E2%89%A53.11-b0703c?logo=python&labelColor=6b3d1f&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/built%20with-PyTorch-b0703c?logo=pytorch&labelColor=6b3d1f&logoColor=white)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-b0703c?labelColor=6b3d1f)](LICENSE)

[![CI](https://img.shields.io/github/actions/workflow/status/AdaptiveMotorControlLab/acorn/ci.yml?branch=main&label=CI&logo=githubactions&color=b0703c&labelColor=6b3d1f&logoColor=white)](https://github.com/AdaptiveMotorControlLab/acorn/actions/workflows/ci.yml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-b0703c?logo=ruff&labelColor=6b3d1f&logoColor=white)](https://docs.astral.sh/ruff/)
[![Status: alpha](https://img.shields.io/badge/status-alpha-b0703c?labelColor=6b3d1f)](CHANGELOG.md)
[![GitHub stars](https://img.shields.io/github/stars/AdaptiveMotorControlLab/acorn?style=flat&logo=github&color=b0703c&labelColor=6b3d1f&logoColor=white)](https://github.com/AdaptiveMotorControlLab/acorn/stargazers)

[📚 Documentation](https://adaptivemotorcontrollab.github.io/acorn/) |
[🚀 Quickstart](#quickstart) |
[🛠️ Installation](https://adaptivemotorcontrollab.github.io/acorn/start/installation.html) |
[💡 Demos](#demo-notebooks)

[🔁 Reproduce the paper](#reproduce-the-paper) |
[🪲 Reporting issues](https://github.com/AdaptiveMotorControlLab/acorn/issues) |
📄 Paper (preprint coming soon)

</div>

---

You've found ACORN 🌰, our novel training method that can be used in 🦓 [CEBRA](cebra.ai) (and beyond) to make robust neural decoders for Brain-Computer Interface (BCI) applications. We show that ACORN works for language (attempted handwriting and speech) and for motor decoding. It can be use in a supervised or self-supervised manner, on a single dataset or with ACORN-Multi, trained jointly on many to built larger-scale models. New to the idea? [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html) explains it in plain language 🖤.

TL;DR: BCIs decode movement or text from neural activity, but the recordings drift from day to day, so a decoder trained yesterday gets worse today and the user has to recalibrate it with fresh, labelled data from the new session. ACORN trains a neural encoder with a contrastive objective against worst-case perturbations of its input (a PGD attack inside an ℓ<sub>2</sub> ball), so that the embedding keeps what is stable across days and ignores what is not. A decoder trained on earlier recording days (the *seen days*) then decodes later days it has never seen (the *unseen days*) zero-shot: no new data, no labels and no parameter updates from the new session.

<p align="center">
  <img src="docs/_static/media/acorn-multi-motor-readme.gif" alt="Animation of ACORN-Multi on two motor datasets: each spike raster enters through its own input layer, one shared encoder maps both into a three-dimensional embedding, and a decoder per dataset predicts the cursor path, drawn dashed against the true solid path." width="720">
  <br>
  ACORN-Multi on two motor datasets: one shared encoder, a decoder per dataset. <a href="https://adaptivemotorcontrollab.github.io/acorn/">See the language animation on the documentation site.</a>
</p>

<p align="center">
  <img src="docs/_static/figures/fig1_overview.png" alt="Overview of ACORN on handwriting decoding: neural activity is decoded into characters; a reference sample is perturbed by PGD inside an l2 ball; the encoder is trained on clean and perturbed samples; at test time the frozen model decodes unseen days, and a language model refines the output." width="100%">
  <br>
  Train on earlier days, decode later days with frozen parameters, then refine with a language model.
</p>





## Key results

Offline results from the paper on eight datasets: four language (NLP10, NLP21, Speech24, Speech45) and four macaque motor (CO-M, RT-M, IW-J, PG-P). No model sees a trial from an unseen day, and ACORN gets no calibration data from those days.

| Result | Pool | ACORN-Multi | ACORN | Compared with |
|---|---|---|---|---|
| Language error (lower is better) | all test days | 0.239 | 0.254 | CORP 0.428, GRU-ADV 0.392 |
| Language error (lower is better) | unseen days only | 0.330 | 0.350 | CORP 0.550, GRU-ADV 0.516 |
| Motor R² (higher is better) | all evaluated sessions | 0.572 | 0.527 | CycleGAN 0.256 |

- Pools. "All test days" pools the seen-day test set and the unseen-day test set. "Unseen days only" is the number to watch, because the model never saw those days. On all test days, ACORN-Multi's 0.239 against CORP's 0.428 is a 44.2% reduction.
- Language error is a macro-average over twelve dataset-and-metric combinations (CER or PER before the language model, CER and WER after it), averaged over five training seeds. CORP is the lowest-error previously published method and GRU-ADV (a GRU trained adversarially) the lowest-error baseline.
- Motor R² is the mean over all evaluated sessions of the four macaque datasets, most of them unseen days. CycleGAN is the best-scoring method that recalibrates: it realigns on the unlabelled neural data of each later day, whereas ACORN receives none.
- Scope. Offline decoding of recorded trials from the same participant, task and array as in training. See [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html#scope-of-the-results).

## Installation

ACORN needs Python 3.11 or newer and PyTorch. A GPU is strongly recommended for training and optional for loading pretrained models.

```bash
pip install "acorn[plot] @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"
python -c "import acorn; print(acorn.__version__)"
```

| Extra | Adds |
|---|---|
| `plot` | `matplotlib`, for `acorn.viz` and the plots in the demo notebooks |
| `docs` | The Sphinx stack that builds the documentation site |
| `dev` | Test and lint tools (includes `plot`) |

Combine extras with a comma, for example `acorn[plot,docs]`. CEBRA and the XDS loader ship inside the package (`acorn._vendor`), so there is nothing else to install. If the default PyTorch wheel does not suit your CUDA driver, install a matching build first (see the [PyTorch selector](https://pytorch.org/get-started/locally/)).

Development install (to edit the code, run the scripts in `examples/`, or run the tests), with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/AdaptiveMotorControlLab/acorn.git
cd acorn
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q        # needs no datasets and no GPU
```

## Quickstart

Train ACORN on the macaque CO-M dataset and compare the seen-day test set with the unseen days. The data downloads on first use into `./data` (or the folder named by `ACORN_DATA_DIR`). These are the settings of the [CO-M demo](examples/notebooks/demo_macaque_com.ipynb); use a GPU.

```python
import acorn

cfg = acorn.TrainConfig(
    dataset_keys=["co_m"],        # macaque dataset CO-M; several keys give ACORN-Multi
    n_batch=2500,                 # encoder steps
    n_decoder_batches=2500,       # decoder steps
    enc_optimizer="Adam", enc_lr=0.02, enc_lr_decay=0.1, enc_grad_clip=5.0, batch_size=1024,
    zscore=True, decoder_keep_best=True,
    adv=acorn.AdvConfig(enabled=True, eps=0.5, style="channel"),  # enabled=False gives CEBRA
    seed=0, assume_yes=True,      # assume_yes: download without asking first
)
result = acorn.train_model(cfg)

scores = result.metrics["per_dataset"]["co_m"]
print(f"seen-day test R2: {scores['r2_seen_test']:.3f}")    # test trials of the training day
print(f"unseen-day R2   : {scores['r2_mean_unseen']:.3f}")  # mean over days never trained on
```

Language datasets (NLP10, NLP21, Speech24, Speech45) use `SequenceTrainConfig`, or skip training and load a pretrained pack. They are hosted on Dryad and need free API credentials ([Data sources](https://adaptivemotorcontrollab.github.io/acorn/guides/data-sources.html)).

```python
cfg = acorn.SequenceTrainConfig(dataset_keys=["nlp21"], adv=acorn.AdvConfig(eps=0.8), assume_yes=True)
result = acorn.train_model(cfg)                    # a full run (20,000 steps): use a GPU
result = acorn.load_pretrained("nlp21-acorn")      # or load ACORN trained on NLP21, no data needed
```

Next: how to read [seen and unseen days](https://adaptivemotorcontrollab.github.io/acorn/concepts/seen-and-unseen-days.html), plots with `acorn.viz`, robustness checks with `acorn.eval.evaluate_robustness`, and saving a run with `acorn.save_run`. The full walkthrough is the [Quickstart](https://adaptivemotorcontrollab.github.io/acorn/start/quickstart.html).

## Demo notebooks

<details>
<summary>Details (click to expand)</summary>

Nine notebooks run ACORN on real recordings. Eight train it end to end. Four of them also train CEBRA (ACORN with the adversarial term off) and compare the two, on unseen days, under noise or attack, or both: `demo_nlp21`, `demo_language_multi`, `demo_perich_single` and `demo_hippocampus_single` (the rat demo trains CEBRA with CEBRA's own recipe, a longer encoder training and an MLP decoder). The two macaque demos compare ACORN with a Baseline instead (trained without the adversarial term, without z-scoring and with an MLP decoder), on seen and unseen days and under attack. `demo_perich_multi` and `demo_hippocampus_multi` train ACORN-Multi alone and test it on clean input and under perturbation. `demo_nlp21_lm` trains nothing: it loads the released NLP21 models from the Hugging Face Hub and adds a language model, which runs in Docker, so that notebook is for your own machine and not for Colab. Every notebook is saved with its outputs, so you can read it without running it.

</details>

Each notebook downloads its own data and opens with a Requirements table (GPU, run time, download size). Check it before you run one:

- `demo_macaque_com`, `demo_nlp21`, `demo_perich_single` and the two hippocampus demos say that a free Colab GPU (L4) is enough.
- The two ACORN-Multi motor demos (`demo_macaque_multi`, `demo_perich_multi`) need one GPU and are slower on a free one.
- `demo_language_multi` trains at the paper's 20,000 steps and needs a data-centre GPU for many hours, so it does not fit a free Colab session (read its saved outputs instead).
- `demo_nlp21_lm` needs Docker and about 64 GiB of RAM, so it runs only on your own machine (it has no Colab link).

The run times in the table are the ones in the notebooks' Requirements tables.

| Notebook | What it shows | Dataset | Colab |
|---|---|---|---|
| [`demo_macaque_com`](examples/notebooks/demo_macaque_com.ipynb) | ACORN against a Baseline (no adversarial term, no z-scoring, MLP decoder) on the seen day and the 10 unseen days of CO-M, centre-out reaching by monkey M (mean unseen R² 0.661 against −0.507), with the decoded reach trajectories (≈ 40 min on a Colab L4). A good first demo. | CO-M | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_com.ipynb) |
| [`demo_macaque_multi`](examples/notebooks/demo_macaque_multi.ipynb) | ACORN-Multi against a Baseline trained on the same four macaque datasets: one shared encoder, scored on the seen and unseen days of each dataset and under a PGD attack, ε = 0.5 (≈ 30 min on a data-centre GPU; roughly 1 to 1.5 h on a free Colab L4, an estimate). | CO-M, RT-M, IW-J, PG-P | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_multi.ipynb) |
| [`demo_perich_single`](examples/notebooks/demo_perich_single.ipynb) | ACORN against CEBRA on each of four Perich sessions (one per monkey) under a strong PGD attack, ε = 1.0 (≈ 1.5 to 2 h on a Colab L4 for all four, an estimate). | Perich | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_single.ipynb) |
| [`demo_perich_multi`](examples/notebooks/demo_perich_multi.ipynb) | ACORN-Multi alone: one shared encoder over four Perich sessions, scored on each session on clean input, with Gaussian noise (σ = 0.75) and under a PGD attack (ε = 0.5) (≈ 15 min on a data-centre GPU; about 30 to 45 min on a free Colab L4, an estimate). | Perich | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_multi.ipynb) |
| [`demo_nlp21`](examples/notebooks/demo_nlp21.ipynb) | ACORN against CEBRA on attempted handwriting, with lighter models than the paper's (3,000 steps, one seed): character error on seen and unseen days before any language model (0.277 against 0.411 over all test sentences), with the lowest-CER example sentences (≈ 1 to 2 h on a free Colab L4, an estimate). | NLP21 | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_nlp21.ipynb) |
| [`demo_nlp21_lm`](examples/notebooks/demo_nlp21_lm.ipynb) | No training: released ACORN and CEBRA models decode NLP21, and the error (CER and WER) is compared before and after an n-gram and a neural language model, with example sentences (the first 20 of each group, sorted by WER) (needs Docker and about 64 GiB RAM; ≈ 8 min on one RTX A5000, plus the first-run downloads). | NLP21 | local only (Docker) |
| [`demo_language_multi`](examples/notebooks/demo_language_multi.ipynb) | ACORN-Multi against CEBRA, trained jointly on four language datasets with the paper's model and schedule, with the lowest-CER example sentences (heavy: many hours on a data-centre GPU, about half a day to a day by estimate, and about 20 GB to download). | NLP10, NLP21, Speech24, Speech45 | [![Open in Colab, but not runnable on a free GPU](https://img.shields.io/badge/Colab-not%20for%20a%20free%20GPU-lightgrey?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_language_multi.ipynb) |
| [`demo_hippocampus_single`](examples/notebooks/demo_hippocampus_single.ipynb) | Beyond the paper: ACORN against CEBRA on position decoding for one rat, under Gaussian noise (σ = 0.5) and a PGD attack (ε = 0.2) (≈ 13 min on a data-centre GPU; roughly 25 to 40 min on a free Colab L4, an extrapolation). | Rat hippocampus | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_single.ipynb) |
| [`demo_hippocampus_multi`](examples/notebooks/demo_hippocampus_multi.ipynb) | Beyond the paper: ACORN-Multi, one shared encoder for four rats, scored on each rat on clean input and under a PGD attack (ε = 0.2), with decoded position and embeddings (≈ 40 min on a data-centre GPU, an estimate; roughly 1.5 to 2 h on a free Colab L4, a rough guess). | Rat hippocampus | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_multi.ipynb) |

> **Most demos use lighter settings than the paper.** They train for fewer steps, on fewer sessions or with smaller models, with one seed instead of five, so expect scores that differ from the paper's. `demo_language_multi` keeps the paper's model and schedule and lightens only the evaluation (one seed, no language model); `demo_nlp21` trains lighter models (3,000 steps, a 2-layer GRU decoder) so that it fits a free Colab GPU; `demo_nlp21_lm` trains nothing. The opening "Lighter settings" box of each paper-dataset notebook lists exactly what differs. The two hippocampus demos are supplementary: they match no figure or table of the paper.

## Reproduce the paper

Every paper experiment is a named experiment in [`examples/reproduction/`](examples/reproduction/): `python examples/reproduction/run.py list` prints the catalog, `run <id>` trains one at its full training schedule and `eval <run-dir>` re-scores a saved run. The [Reproduce the paper](https://adaptivemotorcontrollab.github.io/acorn/reproduce.html) page maps every figure and table to its experiment ids. The scripts in [`examples/`](examples/) remain as quick entry points, one per experiment. Pass `--seed` to repeat a run with other seeds.

```bash
export ACORN_DATA_DIR=/path/to/data      # where datasets are downloaded (default ./data)
python examples/macaque_iwj_acorn.py --output-dir runs/iwj --seed 42     # paper Fig. 4, Table 13
```

The published baselines (CORP, CycleGAN, ADAN and others) enter the comparison through the numbers reported in the paper's tables.

## Repository layout

```text
acorn/              the installable package: everything you import
├── data/             dataset registry, downloads and loaders (motor and language)
├── models/           encoders, decoders and recipes
├── train/            configs, contrastive and adversarial training
├── runners/          train_model: runs a config end to end
├── eval/             R², CER, WER and PER, noise and PGD robustness, consistency
├── viz/              plots in the paper palette (extra: plot)
├── io.py             save_run and load_run
├── lm/               optional language-model rescoring (Docker)
└── _vendor/          vendored, modified CEBRA (cebra/) and XDS loader (xds/)
examples/           training scripts for the paper's experiments (some lighter than the paper)
└── notebooks/        the nine demo notebooks
docs/               source of the documentation site
tests/              unit tests; they need no datasets and no GPU
```

## Datasets

ACORN downloads the recordings it needs on first use. Where each one lives, its size and what it needs (for example Dryad credentials) are on the [Data sources](https://adaptivemotorcontrollab.github.io/acorn/guides/data-sources.html) page.

| Dataset | What it is | Source |
|---|---|---|
| NLP10, NLP21 | Language: attempted handwriting, participant T5 (NLP21 about three years after NLP10) | Dryad: [NLP10](https://datadryad.org/dataset/doi:10.5061/dryad.wh70rxwmv), [NLP21](https://datadryad.org/dataset/doi:10.5061/dryad.hqbzkh1p6) |
| Speech24, Speech45 | Language: attempted speech, participants T12 and T15 | Dryad: [Speech24](https://datadryad.org/dataset/doi:10.5061/dryad.x69p8czpq), [Speech45](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85) |
| CO-M, RT-M | Macaque motor: centre-out and random-target reaching, hand kinematics | Dryad: [Ma et al. 2023](https://datadryad.org/dataset/doi:10.5061/dryad.cvdncjt7n) (XDS format) |
| IW-J | Macaque motor: isometric wrist task, EMG of 7 forearm muscles | Dryad: [Ma et al. 2023](https://datadryad.org/dataset/doi:10.5061/dryad.cvdncjt7n) (XDS format) |
| PG-P | Macaque motor: power grasp, EMG of forearm and hand muscles | Dryad: [Ma et al. 2023](https://datadryad.org/dataset/doi:10.5061/dryad.cvdncjt7n) |
| Perich (111 sessions) | Macaque reaching sessions from four monkeys, used for the robustness tests | [DANDI 000688](https://dandiarchive.org/dandiset/000688) |
| Rat hippocampus | Beyond the paper: CEBRA's classic benchmark, used only in the supplementary demos | Figshare |

## Citation

If you use ACORN, please cite the paper. It is a preprint; the full reference (authors and link) will be added when it is posted.

```bibtex
@article{acorn2026,
  title  = {Robust neural embeddings enable recalibration-free neural decoders},
  year   = {2026},
  note   = {Preprint. Authors and link will be added when it is posted.}
}
```

To cite the software itself, use this repository and the version you ran (`acorn.__version__`). ACORN builds on CEBRA, so please also cite [CEBRA](https://cebra.ai) (Schneider, Lee and Mathis, *Nature*, 2023).

## License, Patent, and third-party code

The code in `acorn/` (except `acorn/_vendor/`), `examples/`, `tests/` and `docs/` is released under the [Apache-2.0](LICENSE). However, the use of CEBRA for BCI application is covered under US patent [US12499131B2](https://patents.google.com/patent/US12499131B2). If you want to license this technology, please contact Prof. Mackenzie Weygandt Mathis.

The vendored code under `acorn/_vendor/` keeps its own terms and is not covered by our license: the CEBRA fork is Apache-2.0, and the XDS loader comes from an upstream project that publishes no license. The inventory, the licenses and our modifications are in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Issues and changes

Questions, bug reports and feature requests: the [issue tracker](https://github.com/AdaptiveMotorControlLab/acorn/issues). Changes between releases are in [`CHANGELOG.md`](CHANGELOG.md).

## Acknowledgements

ACORN builds on [CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (Apache-2.0); a modified copy ships in `acorn/_vendor/cebra`. The macaque datasets are read with a Python snapshot of the [XDS](https://github.com/limblab/xds) loader from the Limb Lab, which ships in `acorn/_vendor/xds`. We thank the groups that shared their recordings; please cite the original dataset papers when you use their data.
