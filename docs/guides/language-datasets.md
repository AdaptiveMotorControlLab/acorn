# Language datasets

The *language datasets* are recordings of people with paralysis attempting to write or speak sentences, which ACORN decodes into text. The paper uses four.

| Paper name | Dataset key | Task | Participant |
|---|---|---|---|
| NLP10 | `nlp10` | Attempted handwriting | T5 |
| NLP21 | `nlp21` | Attempted handwriting | T5, about three years later |
| Speech24 | `speech24` | Attempted speech | T12 |
| Speech45 | `speech45` | Attempted speech | T15 |

Their chronological split into seen and unseen days is in [Seen and unseen days](../concepts/seen-and-unseen-days.md). All four are hosted on Dryad and need an API account; see [Data sources](data-sources.md).

## How language training differs

For these datasets the label is a **transcript**, a sentence that is shorter than the neural recording and not aligned to time bins. So the encoder and a GRU decoder are trained together with a **CTC** loss (the standard loss for unaligned sequences), using `SequenceTrainConfig` instead of `TrainConfig`. `acorn.train_model` picks the right runner from the config class. [Language decoding](../concepts/language-decoding.md) explains CTC, CER, PER and WER.

## Train ACORN

```python
import acorn

cfg = acorn.SequenceTrainConfig(
    dataset_keys=["nlp21"],
    recipe="offset36_ctc",        # the language recipe (the default)
    n_batch=20000,                # training steps
    batch_size=16,
    embedding_dim=64,
    hidden_dim=256,
    adv=acorn.AdvConfig(enabled=True, eps=0.8, style="channel"),
    assume_yes=True,              # do not ask before downloading
)
result = acorn.train_model(cfg)
print(result.metrics["cer_mean"])
```

These are the paper's language settings, and the same as `examples/nlp21_acorn.py`; the experiment `nlp21-acorn` in [Reproduce the paper](../reproduce.md) runs them at the full schedule. The rest of the paper's values are the defaults of `SequenceTrainConfig`: a 5-layer bidirectional GRU of 1,024 units (`layers=5`, `hidden=1024`, `bidir=True`) and encoder learning rate `enc_lr=0.02`. Mind the two widths: `hidden_dim` is the width of the ACORN encoder (256), `hidden` the width of the GRU decoder.

- One key gives single-dataset **ACORN**. Pass all four (`["speech24", "nlp10", "nlp21", "speech45"]`) for **ACORN-Multi**; the recipe is the same.
- `eps=0.8` is the paper's perturbation radius for the language datasets. Set `enabled=False` for the **CEBRA** baseline.
- Dryad file downloads need `DRYAD_CLIENT_ID` and `DRYAD_CLIENT_SECRET` in the environment. See [Data sources](data-sources.md#dryad-language-datasets).

## Read the result

`result.metrics` holds the pre-LM scores, that is the error of the plain greedy CTC decoding of the characters (handwriting) or phonemes (speech):

- **CER** for handwriting and **PER** for speech, the error rate per character or per phoneme,
- reported per dataset, in `result.metrics["per_dataset"][key]["cer"]`, and as a mean across the datasets you trained, in `result.metrics["cer_mean"]`. The key is `cer` for the speech datasets too, where the value is the phoneme error rate.

Each score pools the whole test set of a dataset: the seen-day test set and the unseen days together. For the two separately, call `acorn.eval.seen_unseen_errors(result)`: it returns the pre-LM `seen`, `unseen` and `all` error of each dataset, where `all` is the score above.

The paper's headline numbers are **post-LM** word and character error rates, after the language-model stage below, so they are not directly comparable to the pre-LM scores.

## Language-model rescoring (optional)

A language model corrects the raw decoding using what it knows about English. The paper applies one after decoding. Here it is an **optional next step** on a saved run; `train_model` never turns it on.

```python
import acorn
from acorn.io import save_run
from acorn.lm import rescore_export

save_run(result, "runs/nlp21")
report = rescore_export("runs/nlp21", assume_yes=True)
print(report["ngram_wer"], report["lm_wer"])
```

If you export the logits yourself, you can rescore in the same call with `export_all_sessions(..., use_lm=True, assume_yes=True)` from `acorn.eval.sequence`. `assume_yes=True` (or `ACORN_DOWNLOAD_YES=1`) skips the confirmation prompt; the graphs still download.

Start with handwriting (`nlp21`, `nlp10`). Speech uses the same API on a much heavier machine.

### What you need

- **Docker**, on your `PATH` with the daemon running. The first call builds two images (Kaldi on CPU, a neural language model on CUDA). You do not install Kaldi or `transformers` on the host.
- Handwriting can run the neural step on CPU (slowly). Speech needs Docker's NVIDIA runtime (`nvidia-container-toolkit`, so that `docker info` lists `nvidia`), not only `nvidia-smi` on the host.

### What the call does

1. Checks Docker (and the NVIDIA runtime for speech).
2. Builds the two images if they are missing.
3. Downloads the Kaldi decoding graphs from Dryad if they are not cached.
4. Runs an n-gram decode, then a neural language model.
5. Returns a metrics dict with `ngram_wer` and `lm_wer`, plus per-sentence `lm_wer_by_sentence` and `lm_cer_by_sentence`.

### Disk, RAM and cache

| | Handwriting (NLP10, NLP21) | Speech (Speech24, Speech45) |
|---|---|---|
| RAM | about 64 GiB | about 350 GiB |
| Language model | GPT-2 XL (about 6 GB) | OPT-6.7B, 8-bit (about 7 GB) |
| Decoding graphs | 3-gram, about 3.6 GB download | 5-gram, about 38 GB compressed; plan on about 160 GB free while extracting |

Graphs are cached under `~/.cache/acorn/lm` (set `ACORN_LM_CACHE` to move them). Hugging Face weights use `HF_HOME` or `~/.cache/huggingface` and are mounted into the neural container. The Docker memory limit is `min(preset, floor(0.9 x host RAM))`.

### Settings match the NLP21 release

ACORN reuses the decoding settings of the NLP21 data release (the CORP baseline): handwriting uses a 3-gram graph plus GPT-2 XL, and speech uses a 5-gram graph plus OPT-6.7B at 8 bits. The handwriting language model is the Hugging Face PyTorch GPT-2, not the TensorFlow one of the original release: the decoding settings match, the weight stack does not. Speech `paper_comparable` is only the 5-gram plus OPT 8-bit stack with α = 0.5.

### Errors

`LmPrerequisiteError` means the call stopped **before** rescoring: Docker is missing or its daemon is down, speech has no NVIDIA runtime, or the RAM is below the preset after the 90% host cap.

The [NLP21 language-model demo](../demos/index.md) loads the released ACORN and CEBRA packs, decodes, rescores with this stage and compares the error before and after it.
