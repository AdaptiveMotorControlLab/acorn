# Changelog

All notable changes to ACORN are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Pretrained packs now load from the Hugging Face repository
  `MLAdaptiveIntelligence/acorn-weights` (formerly `acorn-bci/acorn-weights`, which redirects
  there). `acorn.load_pretrained(..., repo_id=...)` still accepts any repository.
