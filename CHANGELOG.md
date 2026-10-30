# Changelog

All notable changes to ACORN are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This release brings the repository in line with the paper *Robust neural embeddings
enable recalibration-free neural decoders*: paper names for datasets, models and
metrics, a self-contained package, a documentation site and rewritten demo notebooks.
Every renamed item keeps its old name as an alias, so existing scripts, saved runs,
checkpoints and Hugging Face packs keep loading.

### Added

- **`offset36_gru_ets`**, an opt-in motor recipe: same model as `offset36_gru`, with encode-then-sample encoder training. Other recipes omit the `ets_*` fields from dumps and from `to_legacy_dict()`.

### Reproduction

- Paper experiments in `examples/reproduction/`: a registry (`experiments.py`, ids named as
  in the paper, for example `nlp21-acorn` or `macaque-iwj-acorn`) and a CLI with `run.py list`,
  `run <id>` (full training schedule; `--seed`, `--output-dir`, `--steps-scale`, `--dry-run`,
  `--evaluate`) and `eval <run-dir>` (clean, Gaussian noise and PGD scores of a saved
  time-bin run, written to `robustness.json`). It lives outside the pip package.
- `acorn.io.load_run(config=...)` rebuilds the model from a given config before loading the
  weights, so a saved run can be re-scored without retraining.
- Gaussian-noise seed schedules in `examples/eval_noise.py` (`gaussian_noise_seeds`,
  `seed_schedule`), used by the `eval_robustness_*` scripts.
- Opt-in core knobs: the `gaussian` adversarial style (`uses_pgd_loop` tells the
  single-sample styles from PGD), `random_l2_noise`, `AdvConfig.cache_pos_neg`,
  `encoder_val_every`, `encoder_min_epochs`, `encoder_patience` and the matching
  `decoder_val_every`, `decoder_min_epochs`, `decoder_patience`, plus `decoder_amp_enabled`,
  `decoder_score_window_batch_size`, `decoder_force_packing`, the pgd-decoder options
  `decoder_adv_style`, `decoder_adv_final_grad_clip` and `decoder_adv_val_schedule`, and
  sequence `checkpoint_selection`. Defaults are unchanged (bitwise identical to
  the previous release). Knobs that would be ignored (pgd-decoder options without
  `decoder_adv="pgd"`, GRU-decoder options with `mlp_decoder=True`) raise a `ValueError`. The
  pure l2 primitives live in `acorn.utils.l2_attack`.

### Highlights

- Paper names everywhere. Datasets (`iw_j`, `co_m`, `rt_m`, `pg_p`, `perich_co_c_1`, ...),
  metrics (`r2_seen_test`, `r2_unseen`, ...) and config fields (`embedding_dim`, `hidden_dim`)
  now follow the paper. The old names are still accepted, and old saved runs still load.
- `pip install` works. The vendored CEBRA and XDS code moved into the package
  (`acorn._vendor`), so a plain `pip install` from GitHub is self-contained. `import acorn` no
  longer touches `sys.path`.
- New helpers. `acorn.viz` draws the paper's plots (seen and unseen days, robustness,
  traces, embeddings), `acorn.io` saves and loads runs, and `acorn.eval` gains the
  robustness and summary helpers that the scripts and notebooks use.
- New documentation site, published at <https://adaptivemotorcontrollab.github.io/acorn/>: concepts,
  user guides, a demo gallery, a "Reproduce the paper" page and the API reference.
- Rewritten demo notebooks. Nine notebooks with one template: a Requirements table
  (GPU, run time, download size), a visible training config, quiet training cells (no
  progress bar), seen versus unseen evaluation where the dataset has unseen days, and clean
  outputs. Most run on a free Colab GPU. The language-model notebook trains nothing, needs
  Docker and about 64 GiB of RAM, and runs only on your own machine; the
  four-language-dataset notebook trains at the paper's step count and needs a data-centre GPU
  for many hours, so it does not fit a free Colab session. Four notebooks train CEBRA beside
  ACORN (NLP21, four language datasets, Perich single-session, rat hippocampus single-rat); the
  two macaque notebooks compare ACORN with a Baseline, and the Perich and hippocampus
  ACORN-Multi notebooks train ACORN-Multi alone.
- Renamed example scripts. Scripts are now named `<dataset>_<model>[_<variant>].py` (for
  example `macaque_iwj_acorn.py`, `nlp21_acorn.py`); `examples/README.md` maps each paper figure
  and table to its scripts.

### Added

- Documentation site (Sphinx, MyST-NB, pydata theme), published at
  <https://adaptivemotorcontrollab.github.io/acorn/>: landing page; installation, quickstart and
  pretrained models; concept pages (why ACORN, seen and unseen days, how ACORN trains,
  robustness evaluation, language decoding, glossary); a demo gallery that renders every
  notebook; user guides (motor datasets, language datasets, evaluation, your own data,
  customizing the model, saving and sharing runs, data sources); a "Reproduce the paper"
  page; an API reference; and project pages (changelog, citing, contributing, license,
  third-party code, FAQ).
- ACORN logo (README, site navbar, favicon and social preview card) and two short
  ACORN-Multi animations, motor and language, on the landing page and the matching
  concept pages.
- The repository now lives at <https://github.com/AdaptiveMotorControlLab/acorn>; install,
  clone, Colab and issue links point there.
- `acorn.io`: `save_run` and `load_run` (and `load_checkpoint`), moved out of
  `examples/save_run.py`, which is now a thin shim. `save_run` and `load_run` are also
  exported from `acorn`.
- `acorn.viz`: plots in the paper palette (`plot_seen_unseen_summary`, `plot_r2_by_day`,
  `plot_robustness`, `plot_traces`, `plot_embedding`, `plot_training_curves`,
  `plot_error_by_sentence`, `show_predictions`). Seen and unseen days share a colour, and
  unseen days are hatched, as in the paper. matplotlib is imported lazily, only when a
  plotting function runs.
- `acorn.eval` re-exports the evaluation helpers that scripts and notebooks need
  (`score_under_gaussian_noise`, `l2_attack_eval`, `session_consistency_score`) and adds
  `evaluate_robustness`, `load_eval_data`, `sentence_errors` and `summary_table`.
- Every dataset spec carries a `paper_name` (for example "IW-J", "NLP21", "CO-C 1") that is
  used in logs, plots and docs.
- Dataset lookups (`get_dataset`, `get_sequence_dataset`, `TrainConfig.dataset_keys`,
  `load_pretrained`) accept a canonical key (`iw_j`), a paper name in any case (`IW-J`), or a
  legacy key. The alias map is `acorn.data.aliases.LEGACY_DATASET_KEYS`.
- `acorn.utils.legacy`: helpers that upgrade artifacts written by earlier releases (metric
  keys, plot payloads and manifests, config field names, adversarial styles, state-dict
  names). `load_pretrained` and the model loaders use them.
- Installable extras: `plot` (matplotlib), `docs` (the Sphinx stack) and `dev` (test and lint
  tools, includes `plot`). `pandas` is now a core dependency.
- Package data for the vendored licence and NOTICE files and for the language-model
  sidecars, so a wheel carries them.
- New tests for dataset keys, legacy compatibility, model and checkpoint compatibility, run
  saving and loading, evaluation summaries, PGD budgets and plotting.
- Optional language-model rescoring after a sequence export (`acorn.lm`,
  `rescore_export`, `export_all_sessions(..., use_lm=True)`). Docker sidecars;
  no host `[lm]` extra.
- `device` policy string (`auto|cpu|cuda`) on both configs; resolved in runners.
- `list_datasets()` is the sorted union of time-binned (motor) and sequence (language) keys.
- Sequence-format (language) recipe `offset36_ctc`: joint CTC + InfoNCE on unaligned
  transcripts, Dryad download with size warning, four datasets (`nlp21`,
  `nlp10`, `speech24`, `speech45`), pre-LM error rates from greedy CTC decoding, and an
  LM-adapter export (`acorn.ctc_export.v1.1`).
- `SequenceTrainConfig` (including `recipe`, default `offset36_ctc`) +
  `acorn.train_model(cfg)` dispatch on config class. The two family runners
  never import each other. In-training validation error every 50 steps
  (`validation_every`).
- Durable `history.jsonl` training curves (one row per encoder step and decoder
  epoch) and per-dataset decoder checkpoints (`decoder_<dataset>_best.pt`);
  encoder best-checkpoint moved from `/tmp` into the run directory as
  `encoder_best.pt`.
- Vendored Python-only XDS loader (`acorn/_vendor/xds/`); no nested clone, no MATLAB.
- Apache-2.0 `acorn/_vendor/cebra/LICENSE.md` + `NOTICE`, XDS license status, and
  [THIRD_PARTY.md](THIRD_PARTY.md).
- Declare `h5py` (XDS `.mat` v7.3 loader).
- Declare `py7zr` (dataset Drive archives are 7z).
- Four functions for scoring a language model before and after the language-model stage:
  `acorn.eval.export_logits` (decode the test set of a model that was not just trained, for
  example one from `load_pretrained`, and keep the output on its result),
  `acorn.eval.lm_scores` (pooled WER and CER on seen and unseen days at every stage),
  `acorn.lm.rescore_result` (rescore a run in memory, without an export folder) and
  `acorn.viz.plot_lm_scores` (draw the table of `lm_scores`).
- `acorn.viz.plot_r2_by_day(..., include_seen=False)` draws only the unseen days, in
  recording order. The default (`include_seen=True`) is unchanged.
- `acorn.viz.plot_traces(..., r2_notes=False)` leaves out the per-panel R² labels and the
  R² footnote. The default (`r2_notes=True`) is unchanged.
- Docs: a new "Reading R²" section in Concepts › Seen and unseen days. The demo notebooks
  link to the Concepts pages for R², CTC and the error rates, and to the training phases,
  instead of repeating them.

### Fixed

- `offset36_cebra` runs now save their encoder: the sklearn CEBRA network is a registered
  submodule of `CebraFitModel`, so `save_run` writes its weights and the sizes that rebuild it
  to `checkpoint.pt`, and `load_run(dir, model=...)` restores a model with identical embeddings
  without refitting. Checkpoints written earlier hold no encoder weights and now raise a
  `ValueError` that says so.

### Changed

- Macaque motor datasets (CO-M, RT-M, IW-J, PG-P, and Chewie CO) download from the Ma et al. Dryad deposit (`10.5061/dryad.cvdncjt7n`) instead of Google Drive. They use the same Dryad credentials and checksums as the language datasets; `gdown` is no longer a dependency.
- Relicensed from MIT to Apache-2.0.
- The vendored CEBRA fork and the XDS loader now live inside the package as
  `acorn._vendor.cebra` and `acorn._vendor.xds` and ship in the wheel. `import acorn` no
  longer touches `sys.path`. Imports inside the vendored trees were rewritten, and unused
  parts of CEBRA were pruned (the dataset zoo, the command-line entry point, grid search,
  and the DeepLabCut, Plotly and Matplotlib integrations). See
  [THIRD_PARTY.md](THIRD_PARTY.md).
- Evaluation uses seen and unseen days throughout. The decoder evaluation reports
  `r2_train`, `r2_seen_test`, `r2_unseen` (day index to R²), `r2_mean_unseen`,
  `r2_all_days` and `r2_mean_seen_test`. Sequence runs name their splits `train`,
  `validation` and `test`. Plot payloads are written as `seen.npz` and `unseen.npz` with
  `seen_*` and `unseen_*` manifest keys. Old `metrics.json` files and plot payloads are
  still read (`acorn.utils.legacy.normalize_metrics`).
- Log lines and plot labels say "seen day", "unseen day" and "seen-day test".
- `AdvConfig.style`: `channel` is the per-neuron l2 ball over the 36-bin window (formerly
  `bin`), `time_bin` is the per-time-bin ball over neurons (formerly `cluster_pgd`);
  `global` and `oneshot` are unchanged. The old values are still accepted. The field
  descriptions now describe the real geometry.
- `load_pretrained` maps old config field names and warns about unknown `config.json`
  entries instead of dropping them silently.
- Example scripts and notebooks use the installed public API only: no `sys.path` edits and
  no `examples.*` imports from notebooks. `pytest` resolves the example helpers through its
  `pythonpath`.
- Test suite cleaned up: internal project names removed from test modules, the examples-catalog
  test checks the scripts against `examples/README.md`, and the tests cover the renames and
  their aliases.
- `matplotlib` moved from the core dependencies to the `plot` extra, and `ipykernel` moved
  from the core dependencies to the `dev` extra.
- Continuous integration: the import smoke test follows the new vendored location, and
  ruff and mypy skip `acorn/_vendor`.
- Data root defaults to `./data` under the current working directory
  (`ACORN_DATA_DIR` still overrides).
- Family boundary is label format (`time_bin_aligned` vs `sequence`), not
  task type. `list_recipes()` reports both.
- `DatasetSpec.n_neurons` renamed to advisory `expected_n_neurons`; runners
  infer channel count from loaded data (same 96 for the four time-binned datasets).
- Optional `task_key` on `MultiSessionModel.add_session` (defaults to
  `session_key`).
- `AdvDecEncoderTrainer` is the encoder trainer bundled with
  `offset36_gru_advdec`.
- Public specs (`TrainConfig`, `AdvConfig`, `DatasetSpec`, `RecipeSpec`) are Pydantic models.
- CI installs into a uv virtualenv instead of `--system` (no distro Python 3.11 on GitHub runners).
- Vendored CEBRA uses `packaging.version` instead of `pkg_resources` (missing in modern setuptools/uv envs).
- Declare `joblib` (hard import in vendored CEBRA I/O) and guard optional `cebra.integrations.sklearn`.
- Demo notebooks rewritten around one template: a Colab badge (all but the Docker-based
  language-model notebook, which cannot run on Colab; the four-language-dataset
  notebook has one but needs more than a free GPU), a Requirements table, a visible "lighter settings than
  the paper" note, a commented training config, quiet training cells (no progress bar), seen
  versus unseen evaluation where the dataset has unseen days, robustness checks where
  relevant, and clean outputs. They use `acorn.viz` and `acorn.io` instead of helper code
  outside the package.
- `acorn.viz.plot_trial_features` now uses a neutral blue-red map: blue marks activity below
  a feature's average and red above it.
- Figure 1 on the landing page, Why ACORN, and the README is a transparent PNG (no baked-in
  white background), so it sits on the dark page.
- The first motor demo is now `demo_macaque_com` (CO-M, centre-out reaching, 11 sessions,
  about 0.7 GB) instead of `demo_macaque_iwj`. It shows the decoded reach trajectories.

### Renamed

All old names below still work as aliases unless noted.

- Dataset keys follow the paper. The macaque datasets are `iw_j`, `co_m`, `rt_m` and `pg_p`
  (the previous single-token keys still resolve). Perich sessions are
  `perich_<task>_<subject>_<n>` in the paper's TASK-SUBJECT order (`perich_c_co_1` is now
  `perich_co_c_1`); the on-disk folders are unchanged. The sequence keys `nlp10`, `nlp21`,
  `speech24` and `speech45` are unchanged. The macaque label and unit constants are
  `IWJ_LABEL_NAMES`, `PGP_LABEL_NAMES` and `IWJ_UNIT_NAMES`.
- State-dict compatibility: per-dataset weight names (`ds_<key>`) and the old encoder
  attribute prefix `monkey_encoder.` are remapped when a checkpoint loads, so saved runs,
  pretrained packs and Hugging Face weights written by earlier releases load unchanged.
  Saved `config.json` files with old keys load too.
- Models: `MonkeyEncoder` is `AcornEncoder`, `MonkeyDecoder` is `GRUDecoder`,
  `ClusterPgdMonkeyDecoder` is `AdversarialGRUDecoder` (module `decoder_adversarial`),
  `OneshotMonkeyDecoder` is `RandomNoiseGRUDecoder` (module `decoder_random_noise`),
  `Offset36_multi` is `Offset36MultiEncoder` and `Session_layer` is `SessionInputLayer`.
  The `monkey_encoder` attribute of `MultiSessionModel` and `SequenceMultiTaskModel` is
  `encoder`. The old modules were removed rather than kept as clutter.
- Config fields: `ceb_out` is `embedding_dim`, `ceb_hidden` is `hidden_dim` and
  `periodic_eval_every` is `validation_every` (all three still accepted on input).
- Training internals: `l2_adv_cebra` is `l2_adversarial_step` and `encode_cebra_windows` is
  `encode_windows`.
- The showcase day for trace plots is `showcase_unseen_day` (spec field),
  `showcase_unseen_day_index` and `SHOWCASE_UNSEEN_DAY`.
- Metric keys: see "Changed" above for the new `r2_*` names. The mapping from the old names
  is `acorn.utils.legacy.LEGACY_METRIC_KEYS`.
- Example scripts are named `<dataset>_<model>[_<variant>].py` (for example
  `macaque_iwj_acorn.py`, `nlp21_cebra.py`, `perich_acorn_multi.py`,
  `hippocampus_acorn_multi.py`, `language_acorn_multi.py`). The old `sequence_*`, `hippo_*`
  and `perich_*` scripts map to these names, and the single-dataset scripts that lived in a
  subfolder are now top-level `*_acorn.py` and `*_acorn_matched*.py` files. Evaluation
  scripts are `eval_<what>[_<dataset>].py`. [`examples/README.md`](examples/README.md) maps
  every paper figure and table to its scripts.
- Demo notebooks: `demo_hippo_single` and `demo_hippo_multi` are `demo_hippocampus_single`
  and `demo_hippocampus_multi`; `demo_sequence_multi` is `demo_language_multi`. The other
  notebook names are unchanged.

### Removed

- `acorn.utils.vendor_path` and its `sys.path` bootstrap.
- The top-level `cebra/` and `xds/` folders (moved into `acorn/_vendor/`), and the pruned
  parts of CEBRA listed above.
- Superseded documentation pages: the loose top-level guides (getting started, data,
  adding a dataset, adding a sequence dataset, adding a recipe, language model) and the
  earlier `learn/`, `demos/` family and guide pages. Their content lives in the new site.
- Superseded example scripts (duplicates of the renamed scripts, the one-off demo script
  and the per-dataset evaluation scripts replaced by `eval_robustness_*` and
  `eval_details_*`).
- Training CLI. 0.1.0 shipped a demo CLI; training is Python-only
  (`TrainConfig` / `SequenceTrainConfig` / `train_model`).
- Internal comparison notes from `docs/`.
- Shell scripts that launched jobs on one particular compute environment.
- Optional MLflow tracking extra. Run outputs (`metrics.json` + `history.jsonl`)
  are the system of record.
- `acorn.utils.xds_path.ensure_xds_on_path`. The XDS loader is the vendored package
  `acorn._vendor.xds`.

## [0.1.0] — 2026-08-21

### Added

- Initial public snapshot of ACORN: multi-session CEBRA encoder + per-session GRU decoder.
- Recipe registry with two sibling variants:
  - `offset36_gru` (default)
  - `offset36_gru_advdec` (adversarial decoder + Adam/LinearLR trainer)
- Dataset registry for the four macaque motor datasets (IW-J, CO-M, RT-M, PG-P)
- Demo CLI and Python API (`TrainConfig`, `train_model`)
- Optional MLflow tracking extra, ruff/mypy/pytest CI, and CPU unit tests
