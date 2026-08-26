# Changelog

All notable changes to Acorn are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Removed

- Optional MLflow tracking extra. Run outputs (`metrics.json` + `history.jsonl`)
  are the system of record.
- `acorn.utils.xds_path.ensure_xds_on_path`. `import xds` is the vendored
  package (`xds/__init__.py`); `import acorn` still puts the repo root on
  `sys.path` for CEBRA.

### Added

- Durable `history.jsonl` training curves (one row per encoder step and decoder
  epoch) and per-dataset decoder checkpoints (`decoder_<dataset>_best.pt`);
  encoder best-checkpoint moved from `/tmp` into the run directory as
  `encoder_best.pt`.
- Vendored Python-only XDS (`xds/xds_python/`) in git; no nested clone, no MATLAB.
- Apache-2.0 `cebra/LICENSE.md` + `NOTICE`, XDS license status, and [THIRD_PARTY.md](THIRD_PARTY.md).
- Declare `h5py` (XDS `.mat` v7.3 loader).
- Declare `py7zr` (dataset Drive archives are 7z).

### Changed

- Public specs (`TrainConfig`, `AdvConfig`, `DatasetSpec`, `RecipeSpec`) are Pydantic models.
- CI installs into a uv virtualenv instead of `--system` (no distro Python 3.11 on GitHub runners).
- Vendored CEBRA uses `packaging.version` instead of `pkg_resources` (missing in modern setuptools/uv envs).
- Declare `joblib` (hard import in vendored CEBRA I/O) and guard optional `cebra.integrations.sklearn`.

## [0.1.0] — 2026-08-21

### Added

- Initial public snapshot of **Acorn**: multi-session CEBRA encoder + per-session GRU decoder.
- Recipe registry with two sibling variants:
  - `offset36_gru` (default / mgd8)
  - `offset36_gru_advdec` (mgd14 adversarial decoder + Adam/LinearLR trainer)
- Dataset registry (`jango`, `mihili_co`, `mihili_rt`, `pop`)
- Demo CLI (`run.py` / `acorn`) and Python API (`TrainConfig`, `train_model`)
- Optional MLflow tracking extra, ruff/mypy/pytest CI, and CPU unit tests

[0.1.0]: #010
