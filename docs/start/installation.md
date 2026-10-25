# Installation

ACORN needs Python 3.11 or newer and PyTorch. A GPU is strongly recommended for training and optional for loading pretrained models.

## Install from GitHub

```bash
pip install "acorn @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"
```

Check that it worked:

```bash
python -c "import acorn; print(acorn.__version__)"
```

### Optional extras

| Extra | Adds | Install with |
|---|---|---|
| `plot` | `matplotlib`, for `acorn.viz` and plotting in the demo notebooks | `pip install "acorn[plot] @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"` |
| `docs` | The Sphinx stack for building this site | `pip install "acorn[docs] @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"` |
| `dev` | Test and lint tools (includes `plot`) | `pip install "acorn[dev] @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"` |

Combine extras with a comma, for example `acorn[plot,docs]`.

:::{note}
The two upstream projects that ACORN builds on, CEBRA and XDS, ship inside the package (`acorn._vendor`). You do not install them separately. See [Third-party code](../project/third-party.md).
:::

## Install from a clone (development)

Use this if you want to run the scripts in `examples/`, edit the code, or run the tests. [uv](https://docs.astral.sh/uv/) is the quickest way:

```bash
git clone https://github.com/AdaptiveMotorControlLab/acorn.git
cd acorn
uv venv --python 3.12
uv pip install -e ".[dev]"
pytest -q        # needs no datasets and no GPU
```

With plain `pip`: `python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`.

## GPU notes

- Training uses PyTorch. Install a PyTorch build that matches your CUDA driver first if the default wheel from PyPI does not suit your machine. The [PyTorch install selector](https://pytorch.org/get-started/locally/) gives the right command.
- `device="auto"` (the default in every config) uses CUDA when it is available and falls back to the CPU. Pass `device="cpu"` or `device="cuda"` to force a choice.
- To hide the GPUs from a run, set `CUDA_VISIBLE_DEVICES=""`.
- The scripts in `examples/` are written for one GPU; the largest one (language ACORN-Multi) needs a data-centre GPU with plenty of memory. Each demo notebook states its GPU and run time in a Requirements table.
- The optional [language-model stage](../guides/language-datasets.md#language-model-rescoring-optional) additionally needs Docker and a lot of RAM.

## Google Colab

Most demo notebooks run on Colab; the language-model demo needs Docker (and about 64 GiB of RAM), which Colab does not offer, so it runs only on your own machine, and the four-language-dataset demo (a data-centre GPU, many hours) does not fit a free session, so check a notebook's Requirements table first. In a new notebook choose **Runtime, Change runtime type** and pick a GPU, then install ACORN in the first cell:

```ipython3
!pip install -q "acorn[plot] @ git+https://github.com/AdaptiveMotorControlLab/acorn.git"
```

Colab already provides PyTorch, so the install only adds ACORN and its few extra dependencies. Colab sessions are temporary: data downloaded to `./data` disappears when the runtime is recycled. Mount Google Drive and set `ACORN_DATA_DIR` to a folder there if you want to keep it.

## Where data is stored

ACORN downloads recordings on demand into `./data`, or into the folder named by the `ACORN_DATA_DIR` environment variable. Large downloads ask for confirmation first; pass `assume_yes=True` in a config, or set `ACORN_DOWNLOAD_YES=1`, to skip the prompt. See [Data sources](../guides/data-sources.md) for the per-dataset sizes and credentials.

| Variable | Meaning |
|---|---|
| `ACORN_DATA_DIR` | Root folder for downloaded recordings (default `./data`) |
| `ACORN_DOWNLOAD_YES` | Set to `1` to skip download confirmation prompts |
| `ACORN_LM_CACHE` | Cache folder for language-model graphs (default `~/.cache/acorn/lm`) |
| `HF_HOME` | Hugging Face cache, used for pretrained packs and language-model weights |
| `DRYAD_CLIENT_ID`, `DRYAD_CLIENT_SECRET` | Dryad API credentials, needed to download the language and macaque datasets |

Next: [Quickstart](quickstart.md).
