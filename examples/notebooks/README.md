# Demo notebooks

Jupyter walkthroughs for someone who has read the ACORN draft and wants to
train a public demo. Each notebook uses the Python API
(`TrainConfig` / `SequenceTrainConfig` / `train_model`). The API itself is documented in
[Getting started](../../docs/getting_started.md).

Full training is the default. Time-bin runs take hours on a GPU and download
public data. Set `RESUME_DIR` to a folder written by `examples/save_run.py` to
skip training and plot saved metrics. A generic `save_run` folder is enough
for clean holdout R². Noise and attack comparison needs the eval this
notebook writes (or a live `TrainResult`); otherwise the plots show clean
holdout only. Set `SAVE_DIR` to write a new run.

Bar and trace plots need matplotlib in the same environment as Acorn.

Dryad notebooks include a cell for `DRYAD_CLIENT_ID` / `DRYAD_CLIENT_SECRET`
(leave empty to use the same names from the environment). How to create
those keys: [docs/data.md](../../docs/data.md) (Dryad section). Do not
commit secrets.

There is no language-model step in the motor notebooks. Brain-to-text
rescoring is optional and lives in the NLP21 LM notebook. Single-dataset
NLP10 / NLP21 / Speech24 / Speech45 scripts (and their no-adversarial
comparisons) live in the [examples catalog](../README.md); this folder has
the four-corpus Multi walkthrough plus the existing NLP21 demos.

## Notebooks

| Notebook | What you get | How long |
| --- | --- | --- |
| [demo_perich_single.ipynb](demo_perich_single.ipynb) | ACORN vs CEBRA on one reaching session (paper task M-RT, day 3). Clean / noise / attack R². | Two GPU trainings (2,500 and 5,000 steps). Hours. Data: DANDI. |
| [demo_perich_multi.ipynb](demo_perich_multi.ipynb) | One encoder on many reaching sessions (ACORN-Multi style). Clean / noise / attack R². | 40,000 steps. Many hours. Data: DANDI. |
| [demo_hippo_single.ipynb](demo_hippo_single.ipynb) | ACORN vs CEBRA on rat hippocampus position (Achilles). | Two GPU trainings (2,500 and 5,000 steps). Hours. Data: Figshare. |
| [demo_hippo_multi.ipynb](demo_hippo_multi.ipynb) | One encoder on four rats. Clean / noise / attack R². | 20,000 steps. Hours. Data: Figshare. |
| [demo_macaque_multi.ipynb](demo_macaque_multi.ipynb) | **ACORN-Multi** on IW-J, CO-M, RT-M, and PG-P. Day-0 vs Day-K R² and behavior traces. Optional comparison without adversarial training. | 30,000 steps (and a second 30,000-step run if the comparison flag stays on). Hours. Data: Google Drive. |
| [demo_macaque_multi_baseline.ipynb](demo_macaque_multi_baseline.ipynb) | Same four datasets **without** adversarial training. | 30,000 steps. Hours. Data: Google Drive. |
| [demo_macaque_iwj.ipynb](demo_macaque_iwj.ipynb) | **ACORN** on **IW-J** (isometric wrist EMG). Day-0 vs Day-K and EMG traces. | 30,000 steps (plus optional no-adversarial comparison). Hours. Data: Google Drive. |
| [demo_macaque_iwj_baseline.ipynb](demo_macaque_iwj_baseline.ipynb) | IW-J without adversarial training. | 30,000 steps. Hours. Data: Google Drive. |
| [demo_nlp21.ipynb](demo_nlp21.ipynb) | Brain-to-text handwriting (CTC). ACORN vs a no-adversarial comparison labeled CEBRA in that demo. | Two 20,000-step trainings. Many hours. Data: Dryad (~3.6 GB). |
| [demo_sequence_multi.ipynb](demo_sequence_multi.ipynb) | **ACORN-Multi** on NLP10, NLP21, Speech24, and Speech45. Greedy CER. Optional comparison without adversarial training. | 20,000 steps (and a second 20,000-step run if the comparison flag stays on). Many hours. Data: Dryad (Speech45 is ~11 GB). |
| [demo_nlp21_lm.ipynb](demo_nlp21_lm.ipynb) | Saved NLP21 LM scores, or live `rescore_export` when `ACORN_NB_RUN_NGRAM=1`. | Seconds for the saved plot; hours if you run the LM (Docker, ~64 GiB RAM). |

Script examples (same hypers, no Jupyter) stay in the
[examples catalog](../README.md).
