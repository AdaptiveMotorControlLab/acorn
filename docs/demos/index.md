# Demos

Notebooks are the tutorial path.

| Notebook | Data | GPU |
| --- | --- | --- |
| [demo_nlp21_lm.ipynb](/examples/notebooks/demo_nlp21_lm.ipynb) | Dryad (~3.6 GB) | Yes |
| [demo_nlp21.ipynb](/examples/notebooks/demo_nlp21.ipynb) | Dryad (~3.6 GB) | Yes |
| [demo_perich_single.ipynb](/examples/notebooks/demo_perich_single.ipynb) | DANDI | Yes |
| [demo_perich_multi.ipynb](/examples/notebooks/demo_perich_multi.ipynb) | DANDI | Yes |
| [demo_hippo_single.ipynb](/examples/notebooks/demo_hippo_single.ipynb) | Figshare | Yes |
| [demo_hippo_multi.ipynb](/examples/notebooks/demo_hippo_multi.ipynb) | Figshare | Yes |
| [demo_macaque_iwj.ipynb](/examples/notebooks/demo_macaque_iwj.ipynb) | Google Drive | Yes |
| [demo_macaque_multi.ipynb](/examples/notebooks/demo_macaque_multi.ipynb) | Google Drive | Yes |
| [demo_macaque_multi_baseline.ipynb](/examples/notebooks/demo_macaque_multi_baseline.ipynb) | Google Drive | Yes |
| [demo_sequence_multi.ipynb](/examples/notebooks/demo_sequence_multi.ipynb) | Dryad (Speech45 is ~11 GB) | Yes |

Set `RESUME_DIR` to a folder written by `examples/save_run.py` to skip
training and plot saved metrics. Dryad notebooks need
`DRYAD_CLIENT_ID` / `DRYAD_CLIENT_SECRET`; see [Datasets](../data.md)
(Dryad section).

- [Reaching](reaching.md) — Perich / paper task M-RT
- [Hippocampus](hippocampus.md) — four rats
- [Macaque](macaque.md) — IW-J, CO-M, RT-M, PG-P
- [Handwriting](handwriting.md) — NLP21 train and LM scores
- [Multi-session](multi-session.md) — many keys, one encoder
- [Scripts](scripts.md) — family/recipe catalog
