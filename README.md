# Acorn

Acorn is a multi-session [CEBRA](https://cebra.ai) encoder + GRU decoder for monkey reach / EMG recordings.
Recipe variants of Acorn live in this repository.

It trains a shared contrastive embedding across days/sessions, then fits per-session behavior
decoders on frozen embeddings (bf16 AMP on CUDA).

## Design

Layers are intentionally detached so pieces can be reused independently:

```mermaid
graph TD
    data["acorn/data<br/>registry DatasetSpec, loader, splits"]
    models["acorn/models<br/>interfaces, registry, encoder, decoder"]
    trainpkg["acorn/train<br/>config, adversarial, encoder_trainer"]
    evalpkg["acorn/eval<br/>windowed R2, decoder_probe, plots"]
    utils["acorn/utils<br/>amp, constants, tracking"]
    runners["acorn/runners<br/>multi_session orchestration"]
    runpy["run.py / acorn CLI"]
    launcher["runai_ctl.py"]

    trainpkg --> models
    trainpkg --> data
    trainpkg --> utils
    evalpkg --> models
    evalpkg --> data
    evalpkg --> utils
    runners --> data
    runners --> models
    runners --> trainpkg
    runners --> evalpkg
    runners --> utils
    runpy --> trainpkg
    runpy --> runners
    launcher -->|"subprocess CLI"| runpy
```

| Layer | Responsibility |
| --- | --- |
| `acorn.data` | `DatasetSpec` registry, XDS/Pop loading, z-score splits |
| `acorn.models` | Protocols, `RECIPE_REGISTRY`, encoder / decoder / multi-session |
| `acorn.train` | `TrainConfig` / CLI defaults, CEBRA loaders, adv PGD, encoder trainers |
| `acorn.eval` | Windowed R², post-hoc decoder probes, plot export |
| `acorn.runners` | End-to-end experiment wiring (train → eval → checkpoint) |
| `acorn.utils` | Shared AMP, paths, optional MLflow tracking |

## Quickstart

```bash
# Editable install (prefer uv)
uv pip install -e ".[dev]"

# From the repo root
python run.py --datasets jango --output-dir my_run --seed 42

# Same CLI after install
acorn --datasets jango --output-dir my_run --seed 42

# Explicit recipe (default: offset36_gru)
python run.py --datasets jango --recipe offset36_gru --output-dir my_run

# Disable adversarial training
python run.py --datasets jango,pop --no-adv --output-dir my_run

# Submit the mgd8 Run:ai sweep (50 jobs)
python runai_ctl.py --dry-run
```

Defaults match the **mgd8** recipe: `adv=True`, `adv_style=bin`, `adv_eps=0.8`,
`enc_lr=3e-5`, `batchSize=256`, `nBatch=30000`, `n_decoder_batches=30000`,
`recipe=offset36_gru`.

Outputs land under `runs/<output-dir>/` (`checkpoint.pt`, `metrics.json`, optional `plot_data/`).

Data root defaults to `/data/hossein/data`. Override with:

```bash
export ACORN_DATA_DIR=/path/to/your/data
```

## Install (dev)

```bash
uv pip install -e ".[dev]"
# optional local experiment comparison UI
uv pip install -e ".[tracking]"

pre-commit install   # optional
pytest -q
ruff check acorn run.py tests examples
ruff format --check acorn run.py tests examples
mypy acorn
```

## Python API

```python
from acorn import TrainConfig, AdvConfig, train_model, list_datasets, list_recipes

print(list_datasets())  # ['jango', 'mihili_co', 'mihili_rt', 'pop']
print(list_recipes())  # ['offset36_gru', 'offset36_gru_advdec']

cfg = TrainConfig(dataset_keys=["jango"], output_dir="runs/api_demo", seed=42)
# train_model(cfg)  # requires CUDA
```

## Extending

Priority use-case: try existing recipes on **new datasets**, then add recipes.

- [Adding a dataset](docs/adding_a_dataset.md) — usually one `DatasetSpec` entry
- [Adding a recipe](docs/adding_a_recipe.md) — implement Protocols, `register_recipe`, `--recipe`

```bash
python run.py --datasets my_monkey --recipe my_variant --output-dir try_combo
```

The mgd14 recipe as a Python script (full hypers, not just the `--recipe` flag):

```bash
python examples/mgd14_recipe.py   # requires CUDA
```

## Package layout

```
acorn/
  data/          # DatasetSpec registry, DatasetLoader, splits
  models/        # interfaces, RECIPE_REGISTRY, encoder, decoder, multi-session
  train/         # TrainConfig, adversarial, CEBRA contrastive, encoder trainers
  eval/          # windowed metrics, decoder probe, plot export
  runners/       # train_model orchestration
  utils/         # amp, constants, validation, optional tracking
  cli.py         # console entry point (acorn)
docs/            # how to add datasets / recipes
run.py           # thin wrapper around acorn.cli
runai_ctl.py     # Run:ai job launcher
runai_ctl_core.py
examples/        # Python-interface recipes (e.g. mgd14)
tests/           # fast CPU unit tests
cebra/           # vendored CEBRA fork (Apache-2.0)
xds/xds_python/  # vendored XDS Python loader
THIRD_PARTY.md   # origin, license, and modifications for vendored trees
```

## Vendored dependencies

A clone of this repository is self-contained: you do **not** need to clone CEBRA
or XDS separately. Both live in git as third-party trees (not PyPI deps, not
nested git clones). Inventory, licenses, and modifications:
[THIRD_PARTY.md](THIRD_PARTY.md).

| Path | Status | Why |
| --- | --- | --- |
| `cebra/` | Drifted vendored fork of [CEBRA](https://github.com/AdaptiveMotorControlLab/CEBRA) (Apache-2.0) | Many project-specific edits relative to upstream. Reconciling against an official PyPI release is a tracked future project and is **not** started yet. Importable via `acorn.utils.vendor_path` (repo root on `sys.path`). |
| `xds/xds_python/` | Python-only snapshot of [limblab/xds](https://github.com/limblab/xds) | Fixes a critical `trial_start=gocue_time` bug. MATLAB is omitted. Import path is resolved via `acorn.utils.xds_path` (cwd-independent). |

The MIT `LICENSE` at the repo root covers **only** first-party Acorn code.
`cebra/` and `xds/` keep their own terms (Apache-2.0 and unpublished upstream
license, respectively). They are excluded from the installable wheel.

## Reproducibility

`set_seed(seed)` seeds Python / NumPy / Torch (and CUDA seeds when available).
We do **not** force `cudnn.deterministic`; same seed yields approximately the same
metrics within normal bf16 / cuDNN noise.

## Versioning

Package version is `0.1.0` (see `pyproject.toml` and [CHANGELOG.md](CHANGELOG.md)).
Git tags will follow `vMAJOR.MINOR.PATCH` once a remote is configured.

## License

MIT for first-party code. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
