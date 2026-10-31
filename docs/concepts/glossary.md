# Glossary

Definitions of the terms used across the ACORN docs, notebooks and paper, in alphabetical order.

Where a term names a model or a metric, the entry says where it comes from and how ACORN uses it. Related pages: [why ACORN](why-acorn.md), [seen and unseen days](seen-and-unseen-days.md), [how ACORN trains](how-acorn-trains.md), [robustness evaluation](robustness.md) and [language decoding](language-decoding.md).

```{glossary}
:sorted:

ACORN
  Adversarially COntrastive Robust Network. A training framework that learns session-invariant neural representations by combining a {term}`CEBRA`-style contrastive objective with adversarial training ({term}`PGD` inside an ℓ2 ball). See [why ACORN](why-acorn.md). In prose this documentation writes "ACORN"; `acorn` is the Python package.

ACORN-Multi
  One ACORN model trained jointly on several datasets. Each {term}`source` has its own {term}`projection` (and, by default, its own decoder) and the encoder is shared. In the paper it is trained on all four language datasets, or on the first-session data of all four macaque datasets, or on all 111 Perich sessions. Contrast with single-dataset ACORN, trained on one dataset.

ACORN-RN
  A control model: ACORN with the PGD perturbation replaced by isotropic Gaussian noise projected onto the same ℓ2 ball ("random noise"). It tests whether the benefit comes from perturbing the input at all or specifically from a worst-case perturbation. See [robustness evaluation](robustness.md).

ADAN
  A recalibration-based method for macaque motor decoding. It aligns a later session's neural activity to the seen session with an autoencoder and an adversarial aligner, and therefore uses unlabelled data from each later day.

Baseline
  In the macaque demos, the same encoder trained without the adversarial term and read out by an MLP decoder. It is ACORN's own comparison model, not a published method. See {term}`CEBRA` for the paper's name for the model without the adversarial term.

adversarial training
  Training a model on inputs that have been deliberately perturbed to maximise its loss, so that it stays accurate in a neighbourhood around each input. In ACORN the loss is the contrastive loss and the perturbation is found with {term}`PGD`.

ARPAbet
  A set of phoneme symbols for American English. The speech datasets use 39 ARPAbet phonemes plus a silence token.

beam search
  A search that keeps a small set of the best partial hypotheses while decoding. In the language-model stage it is run over a weighted finite-state transducer to combine decoder probabilities with an {term}`n-gram` prior.

blank
  The special "emit nothing" class of {term}`CTC`. Repeated tokens are merged and blanks are then deleted, and a blank between two identical letters keeps them from merging. It is not the speech silence token.

Brain2Qwerty
  A baseline originally designed for decoding typed sentences from non-invasive MEG or EEG. In the paper its convolutional and transformer stages are applied to intracortical data and trained with CTC.

budget
  See {term}`ε budget`.

CEBRA
  A nonlinear contrastive-learning framework for neural population activity that learns embeddings from reference, positive and negative samples. In this documentation, "CEBRA" also names the model that corresponds to ACORN with the adversarial term removed (the macaque demos call it {term}`Baseline`).

CER
  Character error rate: (substitutions + deletions + insertions) divided by the number of ground-truth characters. Used for handwriting before the language model, and after the language model for all language datasets. Speech pre-LM error is reported as {term}`PER`, not CER.

clean
  Unperturbed. "Clean" inputs and references are the original neural activity, as opposed to adversarially perturbed or noisy versions.

CORP
  A previously published handwriting and speech decoding method (a GRU trained with CTC, with an input layer and random-noise augmentation). It is the lowest-error previously published method in the paper's language comparison.

CTC
  Connectionist temporal classification. A loss that trains a sequence decoder when the target (a sentence) is shorter than the neural recording and not aligned to time bins. It sums over all alignments, using a {term}`blank` symbol and the rule "merge repeats, then remove blanks". See [language decoding](language-decoding.md).

CycleGAN
  A recalibration-based method for macaque motor decoding. It aligns each later day's firing rates to the seen day using generators trained with adversarial and cycle-consistency losses. In the paper it is the best-scoring of the recalibration-dependent methods.

decoder
  The part of the model that maps embeddings to behaviour. In ACORN it is a multi-layer GRU with a linear read-out, trained with CTC for language and mean-squared error for motor tasks. There is one decoder per {term}`source` by default.

distribution shift
  A change in the statistics of the data between training and deployment. In BCIs it is caused by session-to-session {term}`drift`.

drift
  Slow change in neural recordings across sessions: different neurons sampled by the array, electrode impedance, background noise and baseline statistics. It makes a decoder fit on one day less accurate on a later day.

embedding
  The vector the encoder produces for a time bin: d = 64 numbers, normalised onto the unit hypersphere. Decoders read embeddings, not raw spikes.

encoder
  The network that maps a window of neural activity to an {term}`embedding`. In ACORN it is the {term}`offset36` convolutional encoder, shared across sources and preceded by a per-source {term}`projection`.

end-to-end
  A training regime in which the decoding loss also shapes the encoder. It is used for the language datasets with CTC. The alternative is the frozen-encoder regime, where the encoder is trained first and the decoder is fitted afterwards.

ε budget
  The radius ε of the ℓ2 ball within which a perturbation must stay: the largest allowed size of the perturbation. The paper uses ε = 0.8 for language training, and ε = 0.5 for macaque and Perich training and for the test-time attack. Config field `AdvConfig.eps`.

FDA
  A recalibration-based method for macaque motor decoding that aligns a later session by fitting a transformation under a learned model of the seen session's dynamics. In the paper it is given the whole unlabelled training partition of each later day.

GRU
  Gated recurrent unit, a recurrent neural network layer. ACORN's decoder is a multi-layer GRU. The baseline called GRU is a bidirectional GRU decoder trained with CTC.

GRU-ADV
  The same GRU baseline, trained on clean inputs and on adversarial inputs generated by PGD against its own CTC loss. It is the lowest-error baseline in the paper's language comparison (see [what the paper reports](why-acorn.md#what-the-paper-reports)).

hatched bars
  In ACORN figures, bars for {term}`unseen day` results are hatched and seen-day bars are solid, in the same colour. Hatching is used for nothing else.

InfoNCE
  The contrastive loss used by CEBRA and ACORN. It pulls the embedding of a reference towards that of its positive sample and pushes it away from the embeddings of negative samples, using cosine similarity scaled by the {term}`temperature`.

Kaldi
  A speech-recognition toolkit. The language-model stage uses it to build and search a weighted finite-state transducer. In this repository it runs inside a Docker container.

language datasets
  NLP10 and NLP21 (attempted handwriting) and Speech24 and Speech45 (attempted speech), recorded from people with paralysis. See [seen and unseen days](seen-and-unseen-days.md).

LLM
  Large language model. In the language-model stage it rescores the n-best list of candidate sentences, scoring each sentence as a whole. It does not generate text.

LM
  Language model. See {term}`post-LM`, {term}`n-gram` and {term}`LLM`.

macaque motor datasets
  CO-M (centre-out reaching, monkey M), RT-M (random-target reaching, monkey M), IW-J (isometric wrist, monkey J) and PG-P (power grasp, monkey P). They decode hand kinematics or EMG across recording days.

macro-average
  An unweighted mean across datasets and metrics. The paper's language headline numbers are macro-averages over twelve dataset-and-metric combinations (see [what the paper reports](why-acorn.md#what-the-paper-reports)).

n-gram
  A language model that scores a word by the preceding n - 1 words. The language-model stage uses an n-gram graph during beam search (a 3-gram for handwriting in this repository's preset, a 5-gram for speech).

negative
  A sample that should embed far from the reference. In ACORN negatives are drawn from the data distribution and are never perturbed.

NLP10, NLP21
  The two attempted-handwriting datasets from participant T5: 10 sessions in 2019-2020, and 21 sessions in 2022-2023. See [seen and unseen days](seen-and-unseen-days.md).

offset36
  The name of ACORN's encoder family and of its recipes: a convolutional encoder with a 36-bin receptive field (each embedding is computed from 36 consecutive time bins). The recipes are `offset36_gru` (motor), `offset36_gru_ets` (motor), `offset36_ctc` (language) and `offset36_cebra`.

Perich dataset
  A corpus of 111 macaque reaching sessions (centre-out and random-target tasks, four monkeys). It is used as a within-session benchmark for robustness to noise and attacks. Sessions are labelled TASK-SUBJECT, for example CO-C or RT-M.

perturbation
  A small change added to an input. ACORN uses adversarial perturbations during training, and Gaussian noise and PGD perturbations at test time to measure robustness.

PER
  Phoneme error rate: the same (S + D + I) / N definition as CER, computed on phonemes. Used for speech datasets before the language model.

PGD
  Projected gradient descent. An iterative attack: it takes repeated steps in the direction that increases the loss and projects the perturbation back into the ℓ2 ball after each step. ACORN uses 10 steps (PGD-10). Config field `AdvConfig.steps`.

positive
  A sample that should embed close to the reference. It is chosen by similarity in an auxiliary variable: behaviour for supervised training, time for self-supervised training.

POYOP
  A transformer-based neural decoder (also written POYO+) used as a baseline. POYOP-Multi is the version trained jointly on several datasets.

post-LM
  Evaluated after the language-model stage: the final sentence is scored by CER and WER. Contrast with {term}`pre-LM`.

pre-LM
  Evaluated from the decoder output alone, by greedy CTC decoding (most probable token per bin, merge repeats, drop blanks), before any language model. Scored as CER for handwriting and PER for speech.

projection
  A per-source input layer: a single convolution that maps a source's channels onto a common width so that one shared encoder can serve sources with different numbers of neurons.

R²
  Coefficient of determination, the score for motor decoding. 1 is a perfect prediction and 0 is no better than predicting the mean; values can be negative. Higher is better. See {ref}`Reading R² <motor-r2>` for how multi-dimensional targets are averaged and which number to quote.

recalibration
  Using data from a new session to realign the neural representation or retrain the decoder. ACORN decodes new days without it; see [why ACORN](why-acorn.md).

recipe
  A named bundle of encoder, decoder and trainer, selected with `TrainConfig.recipe`. Examples: `offset36_gru` for motor decoding and `offset36_ctc` for language decoding.

reference
  The sample at the centre of a contrastive comparison: the window of activity around a time bin. In ACORN, only the reference is perturbed.

seen day
  A recording session whose training trials were used to train the model. Its test trials form the seen-day test set. See [seen and unseen days](seen-and-unseen-days.md).

self-supervised
  Contrastive training that uses time as the auxiliary variable: the positive is drawn from a temporal neighbourhood of the reference, so no behavioural labels are needed for the encoder. Config: `TrainConfig.conditional = "time"`.

session
  One recording day (in the code, one dataset key).

σ
  The standard deviation of the Gaussian noise added to test inputs in the noise stress test (σ = 0.75). See [robustness evaluation](robustness.md).

source
  A set of recordings that share the same channels, and therefore the same projection. In the cross-day experiments a source is one dataset (one participant and array); in the within-session Perich benchmark each session is its own source.

supervised
  Contrastive training in which behavioural labels choose the positives: samples with similar behaviour are positives. Config: `TrainConfig.conditional = "time_delta"`. A decoder is trained with labels in every configuration.

temperature
  The parameter τ of the InfoNCE loss; smaller values make the comparison between samples sharper. The paper uses τ = 0.4. Config field `TrainConfig.temperature`.

train, validation, test
  The three partitions of a seen day. Training trials fit the model, validation trials choose hyperparameters, and test trials are held out. Unseen days contribute only test trials.

unseen day
  A recording session never used for training, model selection or training statistics. It is decoded with frozen parameters. See [seen and unseen days](seen-and-unseen-days.md).

WER
  Word error rate: the same (S + D + I) / N definition as CER, computed on words. Reported after the language model, for all language datasets.

zero-shot
  Decoding a session the model has never seen, with frozen parameters. Also called recalibration-free decoding; defined in [why ACORN](why-acorn.md).
```

Next: [Get started](../start/quickstart.md)
