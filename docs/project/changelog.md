# Changelog

The full release history is in [`CHANGELOG.md`](https://github.com/AdaptiveMotorControlLab/acorn/blob/main/CHANGELOG.md) in the repository. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.0

The first release accompanies the paper *Robust neural embeddings enable recalibration-free neural decoders*.

- Training with the adversarial contrastive objective for motor (time-binned) datasets and for language (sequence) datasets, through one entry point, `acorn.train_model`.
- ACORN-Multi: joint training of one encoder on several datasets.
- The paper datasets (NLP10, NLP21, Speech24, Speech45, CO-M, RT-M, IW-J, PG-P and the 111 Perich sessions) with automatic download.
- Seen-day and unseen-day evaluation, plus Gaussian-noise and PGD robustness tests.
- Optional language-model rescoring of language runs (Docker).
- Pretrained packs with `acorn.load_pretrained`; saving and loading runs with `acorn.io`.
- Demo notebooks and one script per paper experiment in `examples/`.
