# Language decoding

For handwriting and speech, ACORN's decoder outputs a sequence of characters or phonemes with a CTC loss, which you can score directly (pre-LM) or refine into sentences with an optional language-model stage (post-LM).

## From neural activity to tokens

The four language datasets decode attempted communication into text:

| Datasets | Task | Output tokens |
|---|---|---|
| NLP10, NLP21 | Attempted handwriting: the participant tries to write a sentence letter by letter, as if holding a pen | Characters: 26 letters, a space and four punctuation marks (31 symbols) |
| Speech24, Speech45 | Attempted speech from participants with amyotrophic lateral sclerosis | Phonemes: 39 ARPAbet phonemes plus a silence token (40 symbols) |

Speech decoding works on phonemes, which are produced faster than handwritten characters and overlap in time because of coarticulation.

### Why CTC

A sentence is much shorter than the neural recording that produced it, and nothing says which time bin belongs to which character or phoneme. **Connectionist temporal classification (CTC)** solves this without alignment labels. At every time bin the decoder emits a probability distribution over the tokens plus a special **blank** symbol (the "emit nothing" class). A path of per-bin choices is turned into a sentence by two rules: merge consecutive repeats, then delete blanks. For example, `a, blank, a, a, blank, b, b` becomes `a, a, b`. Training maximises the total probability of all paths that collapse to the true sentence.

The blank also lets two identical letters in a row survive the merge, and it is not the same as the speech *silence* token, which is a real class.

## Pre-LM: reading the decoder directly

**Pre-LM** error is computed from the decoder output alone by **greedy CTC decoding**: take the most probable token in each bin, merge repeats, drop blanks. No dictionary and no language knowledge are involved, so it shows the raw quality of the neural decoder. It is also the quantity the language-model stage has to correct.

Pre-LM is scored at the token level: **CER** for handwriting (characters) and **PER** for speech (phonemes). The paper uses PER for the speech datasets, because their pre-LM tokens are phonemes, not characters.

## The error rates

All three error rates use the same definition. With *S* substitutions, *D* deletions and *I* insertions, the minimum number needed to turn the predicted sequence into the ground-truth sequence of *N* tokens,

$$
\text{Error} = \frac{S + D + I}{N}.
$$

| Metric | Token | Where it is used |
|---|---|---|
| **CER** (character error rate) | character | pre-LM for handwriting; post-LM for all four datasets (on the characters of the final sentence) |
| **PER** (phoneme error rate) | phoneme | pre-LM for speech |
| **WER** (word error rate) | word | post-LM for all four datasets |

Lower is better, and values can exceed 1 when a decoder inserts many tokens. The paper compares the final sentence with the ground truth after lower-casing both and stripping their punctuation. The library does neither: it scores the sentences as they are, so punctuation is part of the score. CER counts every character, punctuation marks included. WER splits the sentence into words and, by default, counts `.` `,` `?` `!` `;` `:` as words of their own (`detach_punct=False`, which the scripts under `examples/` use, keeps them attached to the neighbouring word instead). WER computed here can therefore differ slightly from the paper's.

## Post-LM: refining the output into sentences

The **post-LM** result comes from an optional language-model stage that turns per-bin token probabilities into sentences. It has two parts, as in the earlier handwriting and speech neuroprostheses that the paper builds on:

1. An **n-gram language model** applied during a beam search over a weighted finite-state transducer built in Kaldi. It combines the decoder's token probabilities with a word-level prior and returns a short list of candidate sentences (the n-best list).
2. A **large language model (LLM) rescoring** step, which scores each candidate sentence as a whole and keeps the best one. The LLM only scores candidates; it does not generate text, so it cannot add words that the neural decoder and n-gram search did not propose.

```{raw} html
<figure class="acorn-video-figure">
  <video class="acorn-video" muted loop playsinline preload="none" poster="../_static/media/acorn-multi-language-poster.webp" width="1920" height="504" aria-label="Animation of ACORN-Multi on an attempted-handwriting dataset and an attempted-speech dataset. One shared encoder embeds both; one decoder emits characters and the other emits phonemes; a language model turns each stream into a sentence, shown with its word error rate.">
    <source src="../_static/media/acorn-multi-language.mp4" type="video/mp4">
  </video>
  <figcaption>ACORN-Multi on an attempted-handwriting dataset and an attempted-speech dataset. One shared encoder <i>f</i> embeds both; decoder <i>g</i><sub>1</sub> emits characters and <i>g</i><sub>2</sub> emits phonemes; a language model (LM<sub>1</sub>, LM<sub>2</sub>) turns each stream into a sentence, shown with its word error rate (WER).<span class="acorn-video-open"><a href="../_static/media/acorn-multi-language.mp4">Open full size</a></span></figcaption>
</figure>
```

The stage is **never part of any training objective** and receives no information about the recording day. In the paper it is applied identically to every method, with hyperparameters fixed once from earlier work and never tuned on unseen days. Differences in post-LM error therefore reflect differences in the neural decoder alone.

A decoder whose pre-LM output has few errors benefits more from the language model than one whose errors are everywhere: a few wrong tokens can be repaired using the word-level prior, but dense errors carry through into the sentence.

### What the numbers look like

Taking ACORN on unseen days as an example (lower is better):

| Dataset | Pre-LM | Post-LM CER | Post-LM WER |
|---|---|---|---|
| NLP10 | CER 0.194 | 0.084 | 0.209 |
| Speech45 | PER 0.546 | 0.522 | 0.685 |

Handwriting is decoded well on unseen days, and the language model lowers the error a lot. On speech, ACORN has lower error than the other methods in the paper's comparison. See the [seen and unseen days](seen-and-unseen-days.md) page for how the splits are built, and the paper's tables for all datasets.

## Running the language-model stage in this repository

The language-model stage is optional and heavy. Training and the pre-LM score do not need it.

:::{warning}
The stage needs Docker and a lot of memory. Plan for roughly **64 GiB of RAM** for handwriting (NLP) and about **350 GiB** for speech, plus tens of gigabytes of disk for the language-model graphs and weights. Handwriting is the practical first path. Speech uses the same API on a much heavier machine.
:::

How it works here:

- The n-gram decoder (Kaldi, on CPU) and the neural language model (on CUDA) each run in a **Docker sidecar**. You do not install Kaldi or `transformers` on the host. The first call builds the two images.
- Graphs are downloaded from Dryad on first use and cached under `~/.cache/acorn/lm`. Hugging Face model weights use `HF_HOME` or `~/.cache/huggingface`.
- For handwriting the neural step can fall back to CPU (slowly). Speech needs Docker's NVIDIA runtime, not only `nvidia-smi` on the host.
- If Docker or RAM requirements are not met, the call raises `LmPrerequisiteError` before doing any work.
- The presets in this repository use a 3-gram graph with GPT-2 XL for handwriting, and a 5-gram graph with OPT-6.7B (8-bit) for speech.

A rescoring call takes a saved run directory and returns the n-gram and LM word error:

```python
from acorn.lm import rescore_export

report = rescore_export("runs/nlp21", assume_yes=True)
print(report["ngram_wer"], report["lm_wer"])
```

For the full setup, see the [language datasets guide](../guides/index.md) and the [language-model API reference](../api/language-model.md). The [NLP21 language-model demo](../demos/index.md) runs inference with the released ACORN and CEBRA weights, rescores the output and compares the error before and after the language model.

:::{note}
The paper's methods describe one 3-gram graph and GPT-2 XL, applied across datasets, and leave open whether speech uses a different LLM rescorer. This repository's speech preset uses a 5-gram graph with OPT-6.7B (8-bit). If you compare post-LM speech numbers with the paper, check which stack each side used.
:::

Next: [Glossary](glossary.md)
