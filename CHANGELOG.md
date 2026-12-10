# Changelog

All notable changes to ACORN are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-10

### Changed

- CEBRA is now a regular dependency from PyPI (`cebra>=0.7.0,<0.8`) instead of a modified copy under
  `acorn/_vendor/cebra/`. The parts of that copy ACORN used (signed time-contrastive sampling,
  the L2 adversarial solver and the `AcornCEBRA` estimator behind `offset36_cebra`) are in
  `acorn.train.cebra_ext`. Training and inference give the same numbers as before.
- matplotlib is now installed with ACORN, because `cebra` requires it.

### Removed

- `acorn._vendor.cebra`. Import `cebra` instead.
