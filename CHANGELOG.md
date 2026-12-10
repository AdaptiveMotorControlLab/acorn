# Changelog

All notable changes to ACORN are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Pretrained packs now load from the Hugging Face repository
  `MLAdaptiveIntelligence/acorn-weights` (formerly `acorn-bci/acorn-weights`, which redirects
  there). `acorn.load_pretrained(..., repo_id=...)` still accepts any repository.
- CEBRA is now the PyPI `cebra` dependency (`cebra>=0.6.1,<0.7`) instead of a modified copy
  under `acorn/_vendor/cebra/`. ACORN's additions (signed time-contrastive sampling, the L2
  adversarial solver and the `AcornCEBRA` estimator used by `offset36_cebra`) are in
  `acorn.train.cebra_ext`. Training numerics are unchanged. `acorn._vendor.cebra` no longer
  exists; import `cebra` instead.
- matplotlib is now installed with ACORN, because `cebra` requires it.
