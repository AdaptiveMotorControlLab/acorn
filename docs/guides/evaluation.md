# Evaluation

This guide shows how to score a trained model the way the paper does: on seen and unseen days, and under noise and attack. It assumes you have a `TrainResult` from `acorn.train_model` or `acorn.load_pretrained`.

## Seen versus unseen days

Every training run scores the model on two kinds of day (see [Seen and unseen days](../concepts/seen-and-unseen-days.md) for the protocol):

- the **seen-day test set**: the test trials of each day the model trained on, kept apart from training (for the macaque datasets, the last 20% in time of the day's recording),
- the **unseen-day test sets**: later days the model never touched. This is the number that shows whether recalibration is needed.

For the motor datasets the scores are in `result.metrics["per_dataset"][key]`: `r2_seen_test`, `r2_unseen` (a dict with one value per unseen day), `r2_mean_unseen` and `r2_all_days`. Perich and hippocampus sessions have a single day, so only `r2_seen_test` is meaningful for them.

For the language datasets the pre-LM error rate of each dataset (CER for handwriting, PER for speech) is `result.metrics["per_dataset"][key]["cer"]`, with the mean over datasets in `result.metrics["cer_mean"]`. The key is `cer` for the speech datasets too, and the score pools the seen-day test set and the unseen days; `acorn.eval.seen_unseen_errors(result)` returns the two separately. The post-LM word error rates come from the [language-model stage](language-datasets.md#language-model-rescoring-optional).

Compare ACORN with **CEBRA** by training twice with the same settings, once with `adv=acorn.AdvConfig(enabled=True, ...)` and once with `enabled=False`. The difference between the two runs isolates the effect of the adversarial term.

## Re-score a model

`acorn.eval` contains the scoring functions:

```python
from acorn.eval import evaluate_r2, evaluate_embedding_decoders

# R2 of an encoder + decoder over non-overlapping windows of one recording
r2 = evaluate_r2(encoder, decoder, x, y, device, window_size=256)
```

| Function | What it does |
|---|---|
| `evaluate_r2` | R² over non-overlapping windows of a recording |
| `evaluate_embedding_decoders` | Fits one decoder per dataset on the frozen embeddings and returns the train, seen-day test and unseen-day R² |
| `acorn.eval.sequence.evaluate_sequence_sessions` | Pre-LM CER (handwriting) or PER (speech) per session |
| `acorn.eval.sequence.export_all_sessions` | Writes the logits of every session for the language-model stage |

Full signatures: [API reference](../api/evaluation.md).

## Robustness tests

[Robustness evaluation](../concepts/robustness.md) explains the two stress tests. `acorn.eval` provides one function for each:

```python
from acorn.eval import l2_attack_eval, load_eval_data, score_under_gaussian_noise

key = "perich_co_c_1"                # the dataset key the model was trained with
x, y = load_eval_data(key)           # test bins (T, n_neurons) and labels (T, n_labels)
model, decoder = result.model, result.decoders[key]
device = next(decoder.parameters()).device

# Gaussian noise, sigma = 0.75
r2_noise = score_under_gaussian_noise(
    model, decoder, x, y, std=0.75, session_key=key, device=device
)

# 10-step PGD attack, epsilon = 0.5 (pass epsilon explicitly: the default is much smaller)
x_adv = l2_attack_eval(x, y, model, decoder, session=key, epsilon=0.5, num_steps=10, device=device)
r2_attack = float(decoder.score(model.transform(x_adv, key), y, device))
```

The session key is the canonical dataset key (`perich_co_c_1`, `iw_j`), the same key as in `result.decoders`. If you trained with `zscore=True`, pass `zscore=True` to `load_eval_data` too. `l2_attack_eval` returns the perturbed inputs; decode them with the model and decoder, as in the last line, to get R² under attack. The paper's settings are σ = 0.75 and ε = 0.5 with 10 steps. The default attack radius of `l2_attack_eval` is smaller, so always pass `epsilon`.

`acorn.eval.evaluate_robustness(result, key)` runs the three scores in one call (clean, Gaussian noise and attack) with those settings as defaults, and returns them in a dict with the keys `clean`, `gaussian` and `pgd`.

## Embedding consistency

`acorn.eval.session_consistency_score` measures how similar the embeddings of different sessions are (a wrapper around CEBRA's consistency score). Pass one array of embeddings per session, never a stacked array.

## Evaluation scripts

The scripts `examples/eval_*.py` wrap these helpers for the paper's experiments. They do not train; each takes a `TrainResult`, or prints its usage with `--help`. To re-score a saved motor or Perich run under clean, noise and PGD conditions, use `python examples/reproduction/run.py eval <run-dir>`; see [Reproduce the paper](../reproduce.md#evaluate-a-run).
