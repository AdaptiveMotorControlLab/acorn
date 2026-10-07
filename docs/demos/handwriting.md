---
orphan: true
---

# Handwriting

NLP21 handwriting. Training reports greedy CER. Language-model rescoring
reports word error; that step is not paper WER unless you actually run it.

## [demo_nlp21_lm.ipynb](/examples/notebooks/demo_nlp21_lm.ipynb)

What you get: model inference, then LM-rescored WER/CER (ACORN vs no-adv).

Live rescore: Docker and ~64 GiB RAM.

## [demo_nlp21.ipynb](/examples/notebooks/demo_nlp21.ipynb)

What you get: brain-to-text CTC; ACORN vs no adversarial training.

Dryad credentials: [Datasets](../data.md) (Dryad section).

Next: [Multi-session](multi-session.md)
