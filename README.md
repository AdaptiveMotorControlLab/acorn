<div align="center">

<h1><img src="docs/_static/brand/acorn-wordmark-readme.png" alt="ACORN" width="720"></h1>

### Adversarially robust neural embeddings stabilize brain–computer interface decoding across days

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

You've found ACORN 🌰, our novel training method for robust neural decoders in brain-computer interface (BCI) applications. It runs in 🦓 [CEBRA](https://cebra.ai) (and beyond) and decodes language (attempted handwriting and speech) as well as movement. Train it supervised or self-supervised, on a single dataset, or jointly on many with ACORN-Multi to build larger-scale models. New to the idea? [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html) explains it in plain language 🖤.

TL;DR: BCIs decode movement or text from neural activity, but the recordings drift from day to day, so a decoder trained yesterday gets worse today and the user has to recalibrate it with fresh, labelled data from the new session. ACORN trains a neural encoder with a contrastive objective against worst-case perturbations of its input (a PGD attack inside an ℓ<sub>2</sub> ball), so that the embedding keeps what is stable across days and ignores what is not. A decoder trained on earlier recording days (the *seen days*) then decodes later days it has never seen (the *unseen days*) zero-shot: no new data, no labels and no parameter updates from the new session.

<p align="center">
  <img src="docs/_static/media/acorn-multi-motor-readme.gif" alt="Animation of ACORN-Multi on two motor datasets: each spike raster enters through its own input layer, one shared encoder maps both into a three-dimensional embedding, and a decoder per dataset predicts the cursor path, drawn dashed against the true solid path." width="720">
  <br>
  ACORN-Multi on two motor datasets: one shared encoder, a decoder per dataset. <a href="https://adaptivemotorcontrollab.github.io/acorn/">See the language animation on the documentation site.</a>
</p>

<p align="center">
  <img src="docs/_static/figures/overview.png" alt="Overview of ACORN on handwriting decoding: neural activity is decoded into characters; a reference sample is perturbed by PGD inside an l2 ball; the encoder is trained on clean and perturbed samples; at test time the frozen model decodes unseen days, and a language model refines the output." width="100%">
  <br>
  Train on earlier days, decode later days with frozen parameters, then refine with a language model.
</p>

## Key results

From the paper, on eight datasets: four language (NLP10, NLP21, Speech24, Speech45) and four macaque motor (CO-M, RT-M, IW-J, PG-P).

| Result | Pool | ACORN-Multi | ACORN | Compared with |
|---|---|---|---|---|
| Language error (lower is better) | all test days | 0.239 | 0.254 | CORP 0.428, GRU-ADV 0.392 |
| Language error (lower is better) | unseen days only | 0.330 | 0.350 | CORP 0.550, GRU-ADV 0.516 |
| Motor R² (higher is better) | all evaluated sessions | 0.572 | 0.527 | CycleGAN 0.256 |

- On all test days, ACORN-Multi's 0.239 against CORP's 0.428 is a 44.2% reduction in error. "Unseen days only" scores days the model never saw.
- CORP is the strongest previously published method and GRU-ADV the strongest baseline. CycleGAN is the strongest method that recalibrates: it realigns on each new day's neural data, which ACORN never gets.
- How each number is computed: [Why ACORN](https://adaptivemotorcontrollab.github.io/acorn/concepts/why-acorn.html#what-the-paper-reports).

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

Combine extras with a comma, for example `acorn[plot,docs]`. CEBRA is installed from PyPI as a dependency, and the XDS loader ships inside the package (`acorn._vendor`), so there is nothing else to install. If the default PyTorch wheel does not suit your CUDA driver, install a matching build first (see the [PyTorch selector](https://pytorch.org/get-started/locally/)).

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
    clb=True, decoder_keep_best=True,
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

Each notebook downloads its data, trains on real recordings and is saved with its outputs, so you can read it before you run it. Its opening Requirements table lists the GPU, run time and download size.

| Notebook | What it shows | Run time | Colab |
|---|---|---|---|
| [`demo_macaque_com`](examples/notebooks/demo_macaque_com.ipynb) | Start here. Zero-shot reaching on CO-M: ACORN against a Baseline without adversarial training on the seen day and 10 unseen days, with decoded reach trajectories. Mean unseen-day R² 0.661 against −0.507. | ≈ 40 min, free Colab L4 | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_com.ipynb) |
| [`demo_macaque_multi`](examples/notebooks/demo_macaque_multi.ipynb) | ACORN-Multi: one shared encoder for CO-M, RT-M, IW-J and PG-P against a Baseline, on seen and unseen days and under a PGD attack. | ≈ 30 min on a data-centre GPU, 1 to 1.5 h on Colab | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_macaque_multi.ipynb) |
| [`demo_perich_single`](examples/notebooks/demo_perich_single.ipynb) | ACORN against CEBRA on four Perich sessions, one per monkey, under a strong PGD attack (ε = 1.0). | 1.5 to 2 h, free Colab L4 | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_single.ipynb) |
| [`demo_perich_multi`](examples/notebooks/demo_perich_multi.ipynb) | ACORN-Multi over four Perich sessions, on clean input, under Gaussian noise and under a PGD attack. | ≈ 15 min on a data-centre GPU, 30 to 45 min on Colab | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_perich_multi.ipynb) |
| [`demo_nlp21`](examples/notebooks/demo_nlp21.ipynb) | Attempted handwriting: ACORN against CEBRA on the seen and unseen days of NLP21, with decoded sentences. Character error 0.277 against 0.411 before any language model. | 1 to 2 h, free Colab L4 | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_nlp21.ipynb) |
| [`demo_nlp21_lm`](examples/notebooks/demo_nlp21_lm.ipynb) | No training: the released NLP21 models with an n-gram and a neural language model, error before and after. | ≈ 8 min plus downloads; Docker, 64 GiB RAM | local (Docker) |
| [`demo_language_multi`](examples/notebooks/demo_language_multi.ipynb) | ACORN-Multi against CEBRA on all four language datasets, with the paper's model and schedule. | many hours on a data-centre GPU, ≈ 20 GB of data | [![Open in Colab, but not runnable on a free GPU](https://img.shields.io/badge/Colab-not%20for%20a%20free%20GPU-lightgrey?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_language_multi.ipynb) |
| [`demo_hippocampus_single`](examples/notebooks/demo_hippocampus_single.ipynb) | Beyond the manuscript: ACORN against CEBRA decoding a rat's position, under noise and a PGD attack. | ≈ 13 min on a data-centre GPU, 25 to 40 min on Colab | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_single.ipynb) |
| [`demo_hippocampus_multi`](examples/notebooks/demo_hippocampus_multi.ipynb) | Beyond the manuscript: ACORN-Multi, one shared encoder for four rats, on clean input and under a PGD attack. | ≈ 40 min on a data-centre GPU, 1.5 to 2 h on Colab | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_multi.ipynb) |
| [`demo_hippocampus_fast`](examples/notebooks/demo_hippocampus_fast.ipynb) | Beyond the manuscript: fast multi-session training, one shared encoder for four rats trained in about a minute, then scored by test R². | ≈ 1 min on a data-centre GPU, 2 to 3 min on Colab | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_hippocampus_fast.ipynb) |
| [`demo_nlp10_realtime`](examples/notebooks/demo_nlp10_realtime.ipynb) | Beyond the manuscript: a pretrained NLP10 model reads a handwritten test sentence in real time, with a live figure of the neural activity, the letters and the latency. Nothing is trained. | ≈ 1 min plus downloads | [![Open in Colab](https://img.shields.io/badge/Colab-open-b0703c?logo=googlecolab&logoColor=white&labelColor=6b3d1f)](https://colab.research.google.com/github/AdaptiveMotorControlLab/acorn/blob/main/examples/notebooks/demo_nlp10_realtime.ipynb) |

Most demos train lighter than the paper (fewer steps, one seed) so they fit a free GPU; each notebook lists what it changes. For paper-scale runs, see below.

## Reproduce the paper

Every ACORN experiment of the paper is a named experiment in [`examples/reproduction/`](examples/reproduction/): `python examples/reproduction/run.py list` prints them, `run <id>` trains one, `eval <run-dir>` scores a saved run and `lm <run-dir>` rescores a saved language run with the language model. The [Reproduce the paper](https://adaptivemotorcontrollab.github.io/acorn/reproduce.html) page maps every figure and table to its experiment ids, and the [Figures](https://adaptivemotorcontrollab.github.io/acorn/figures/index.html) page shows the figures. Pass `--seed` to repeat a run with another seed.

```bash
export ACORN_DATA_DIR=/path/to/data      # where datasets are downloaded (default ./data)
python examples/reproduction/run.py run macaque-iwj-acorn --output-dir runs/iwj     # zero-shot motor decoding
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
└── _vendor/          vendored XDS loader (xds/)
examples/           demos and paper reproduction
├── notebooks/        demo notebooks
└── reproduction/     run.py and the experiment registry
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
| Rat hippocampus | CEBRA's classic benchmark, used in the two hippocampus demos | Figshare |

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

The vendored code under `acorn/_vendor/` keeps its own terms and is not covered by our license: the XDS loader comes from an upstream project that publishes no license. CEBRA (Apache-2.0) is a regular PyPI dependency and is not redistributed in this repository. The inventory, the licenses and our modifications are in [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Issues and changes

Questions, bug reports and feature requests: the [issue tracker](https://github.com/AdaptiveMotorControlLab/acorn/issues). Changes between releases are in [`CHANGELOG.md`](CHANGELOG.md).

## Acknowledgements

ACORN builds on [CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (Apache-2.0), installed from PyPI; ACORN's additions to it are in `acorn/train/cebra_ext.py`. The macaque datasets are read with a Python snapshot of the [XDS](https://github.com/limblab/xds) loader from the Limb Lab, which ships in `acorn/_vendor/xds`. We thank the groups that shared their recordings; please cite the original dataset papers when you use their data.
