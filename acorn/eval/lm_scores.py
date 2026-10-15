"""WER and CER of a handwriting run before and after the language model."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from acorn.data.aliases import normalize_dataset_key
from acorn.eval.summary import _lm_by_session, sentence_errors

__all__ = ["LM_STAGES", "lm_scores"]

#: The stages of the language-model pipeline, in order.
LM_STAGES = ("Pre-LM (decoder only)", "n-gram LM", "Post-LM (n-gram + neural LM)")
_DECIMALS = 3


def _pooled(hyps, refs, n_seen, detach_punct) -> dict[str, float]:
    """Pooled WER and CER (edits over reference tokens) on seen days, unseen days and all."""
    from acorn.lm.scoring import score_lm_metrics

    nan = float("nan")
    groups = {"All": slice(None)}
    if n_seen is not None:
        groups = {"Seen": slice(0, n_seen), "Unseen": slice(n_seen, None), **groups}
    out = {f"{g} {m}": nan for m in ("WER", "CER") for g in ("Seen", "Unseen", "All")}
    for name, rows in groups.items():
        if refs[rows]:
            wer, cer = score_lm_metrics(hyps[rows], refs[rows], "nlp", detach_punct=detach_punct)
            out[f"{name} WER"], out[f"{name} CER"] = wer, cer
    return out


def _stage_rows(result: Any, key: str, n_seen, detach_punct, data_dir) -> list[dict[str, Any]]:
    greedy = sentence_errors(result, key, n_seen=n_seen, data_dir=data_dir)
    if greedy.task_key != "nlp":
        raise ValueError(
            f"{key}: only handwriting datasets have a WER before the language model "
            "(speech decodes phonemes)"
        )
    if greedy.references is None:
        raise ValueError(f"{key}: the export has no English transcripts to score against")
    if greedy.decoded is None:
        raise ValueError(f"{key}: the export has no decoded sentences to score")
    export = (getattr(result, "plots", None) or {}).get("export") or {}
    report = _lm_by_session(result).get(key) or export.get("lm")
    if not report or not report.get("decoded"):
        raise ValueError("result has no language-model output; call acorn.lm.rescore_result first")
    refs = [str(t) for t in greedy.references]
    stages = {LM_STAGES[0]: list(greedy.decoded)}
    if report.get("ngram_decoded"):
        stages[LM_STAGES[1]] = [str(t) for t in report["ngram_decoded"]]
    stages[LM_STAGES[2]] = [str(t) for t in report["decoded"]]
    return [
        {"Stage": stage, **_pooled(hyps, refs, greedy.n_seen, detach_punct)}
        for stage, hyps in stages.items()
    ]


def lm_scores(
    results: Any,
    dataset_key: str = "nlp21",
    *,
    n_seen: int | None = None,
    detach_punct: bool = True,
    data_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Pooled WER and CER on seen-day and unseen-day test sentences, before and after the LM.

    One row per method and stage: the decoder alone (greedy CTC decoding, **pre-LM**), the
    n-gram language model (first-best sentence of its beam search) and the neural language
    model rescoring the n-best list (**post-LM**). Every stage is scored the same way, on the
    same sentences: edit operations pooled over the sentences of a group, divided by the
    reference words (WER) or characters (CER) of the group.

    Parameters
    ----------
    results : TrainResult or dict[str, TrainResult]
        Handwriting runs that were exported (:func:`acorn.eval.export_logits`) and rescored
        (:func:`acorn.lm.rescore_result`), or ``{method name: run}``. With several methods the
        table gets a leading ``Method`` column.
    dataset_key : str, optional
        The handwriting dataset (default ``"nlp21"``).
    n_seen : int, optional
        Override the number of leading seen-day test sentences (see
        :func:`acorn.eval.sentence_errors`).
    detach_punct : bool, optional
        Count ``. , ? ! ; :`` as words of their own (the default, as in the language-model
        report) instead of keeping them attached to the neighbouring word.
    data_dir : str or Path, optional
        Dataset folder used to derive the seen/unseen boundary.

    Returns
    -------
    pandas.DataFrame
        Columns ``Stage``, ``Seen WER``, ``Unseen WER``, ``All WER``, ``Seen CER``,
        ``Unseen CER``, ``All CER``, rounded to three decimals.
    """
    from acorn.viz.palette import display_name

    key = normalize_dataset_key(dataset_key)
    if not isinstance(results, Mapping):
        return _frame(_stage_rows(results, key, n_seen, detach_punct, data_dir))
    if not results:
        raise ValueError("results is empty")
    rows = []
    for method, result in results.items():
        for row in _stage_rows(result, key, n_seen, detach_punct, data_dir):
            rows.append({"Method": display_name(str(method)), **row})
    return _frame(rows)


def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    float_cols = frame.select_dtypes("floating").columns
    frame[float_cols] = frame[float_cols].round(_DECIMALS)
    return frame
