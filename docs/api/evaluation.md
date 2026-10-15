# Evaluation

Scores, robustness tests and exports. See the [Evaluation guide](../guides/evaluation.md) for how to use them and [Robustness evaluation](../concepts/robustness.md) for what the tests mean.

## Motor (time-binned)

```{eval-rst}
.. autofunction:: acorn.eval.evaluate_r2

.. autofunction:: acorn.eval.evaluate_embedding_decoders
```

## Robustness and consistency

```{eval-rst}
.. autofunction:: acorn.eval.score_under_gaussian_noise

.. autofunction:: acorn.eval.l2_attack_eval

.. autofunction:: acorn.eval.session_consistency_score
```

## Language (sequence)

```{eval-rst}
.. autofunction:: acorn.eval.sequence.evaluate_sequence_sessions

.. autofunction:: acorn.eval.sequence.export_all_sessions

.. autofunction:: acorn.eval.export_logits

.. autofunction:: acorn.eval.lm_scores

.. autofunction:: acorn.viz.plot_lm_scores
```
