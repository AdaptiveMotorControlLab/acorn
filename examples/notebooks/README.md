# Demo notebooks

Jupyter notebooks that run ACORN on real recordings, each saved with its outputs. Start with `demo_macaque_com`. Run times, hardware and Colab links are in the [demo table](../../README.md#demo-notebooks) and on the [demos page](https://adaptivemotorcontrollab.github.io/acorn/demos/index.html); each notebook's Requirements table has the details.

| Notebook | What it shows |
|---|---|
| [`demo_macaque_com`](demo_macaque_com.ipynb) | ACORN against a Baseline on the seen day and 10 unseen days of CO-M |
| [`demo_macaque_multi`](demo_macaque_multi.ipynb) | ACORN-Multi against a Baseline on four macaque datasets |
| [`demo_perich_single`](demo_perich_single.ipynb) | ACORN against CEBRA on four Perich sessions, under a PGD attack |
| [`demo_perich_multi`](demo_perich_multi.ipynb) | ACORN-Multi on four Perich sessions, clean, noisy and attacked |
| [`demo_nlp21`](demo_nlp21.ipynb) | ACORN against CEBRA on NLP21 handwriting, with decoded sentences |
| [`demo_nlp21_lm`](demo_nlp21_lm.ipynb) | Released NLP21 models rescored with a language model; no training, needs Docker |
| [`demo_language_multi`](demo_language_multi.ipynb) | ACORN-Multi against CEBRA on all four language datasets; needs a data-centre GPU |
| [`demo_hippocampus_single`](demo_hippocampus_single.ipynb) | ACORN against CEBRA on rat position decoding (beyond the paper) |
| [`demo_hippocampus_multi`](demo_hippocampus_multi.ipynb) | ACORN-Multi on four rats |
| [`demo_hippocampus_fast`](demo_hippocampus_fast.ipynb) | Fast ACORN-Multi: four rats trained in about a minute |
| [`demo_nlp10_realtime`](demo_nlp10_realtime.ipynb) | A pretrained NLP10 model reading handwriting in real time, without training |

CEBRA here is ACORN with the adversarial term switched off ([glossary](https://adaptivemotorcontrollab.github.io/acorn/concepts/glossary.html)). The commands behind the paper's numbers are in [`reproduction/`](../reproduction/README.md).

## Running a notebook

- Colab: use the Colab link at the top of the notebook; its setup cell installs ACORN. `demo_language_multi` needs a data-centre GPU, and `demo_nlp21_lm` needs Docker, which Colab does not offer.
- Your own machine: install ACORN with the `plot` extra, as in [Installation](../../docs/start/installation.md), then open the notebook in Jupyter.
- Dryad API keys: the language notebooks (`demo_nlp21`, `demo_nlp21_lm`, `demo_language_multi`), the real-time notebook (`demo_nlp10_realtime`) and the macaque notebooks (`demo_macaque_com`, `demo_macaque_multi`) download from Dryad, which serves files only to free API accounts. Set `DRYAD_CLIENT_ID` and `DRYAD_CLIENT_SECRET` in the environment (on Colab, as Secrets) before the first download, and never commit them. How to create the keys: [Data sources](../../docs/guides/data-sources.md#dryad-language-and-macaque-datasets).
