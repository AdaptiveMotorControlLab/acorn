"""Result summaries: a per-dataset table and per-sentence errors for language runs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from acorn.data.aliases import normalize_dataset_key
from acorn.utils.legacy import normalize_metrics

__all__ = [
    "SentenceErrors",
    "seen_sentence_count",
    "seen_unseen_errors",
    "sentence_errors",
    "summary_table",
]

_DECIMALS = 3
# The token a "character error rate" counts: characters for handwriting, phonemes for speech.
_TOKEN_METRIC = {"nlp": "CER", "speech": "PER"}


def _paper_name(key: str) -> str:
    from acorn.data.registry import dataset_paper_name

    return dataset_paper_name(key)


def _metrics_of(obj: Any) -> dict[str, Any]:
    metrics = getattr(obj, "metrics", obj)
    if not isinstance(metrics, Mapping):
        raise TypeError(f"expected a TrainResult or a metrics dict, got {type(obj).__name__}")
    return normalize_metrics(metrics)


def _is_single(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return True
    return any(k in obj for k in ("per_dataset", "r2_seen_test", "cer", "mode", "metrics"))


def _lm_by_session(obj: Any) -> dict[str, Mapping[str, Any]]:
    export = (getattr(obj, "plots", None) or {}).get("export") or {}
    lm = export.get("lm") or {}
    return {str(s.get("session_key")): s for s in lm.get("sessions") or []}


def _rows_for(obj: Any) -> list[dict[str, Any]]:
    metrics = _metrics_of(obj)
    per_dataset = metrics.get("per_dataset")
    if not isinstance(per_dataset, Mapping):
        per_dataset = {"_": metrics} if ("r2_seen_test" in metrics or "cer" in metrics) else {}
    lm = _lm_by_session(obj)
    rows: list[dict[str, Any]] = []
    for key, m in per_dataset.items():
        name = _paper_name(str(key)) if key != "_" else ""
        row: dict[str, Any] = {"Dataset": name}
        if "r2_seen_test" in m:
            unseen = m.get("r2_unseen") or {}
            row["Seen-day test R²"] = m["r2_seen_test"]
            mean_unseen = m.get("r2_mean_unseen")
            if mean_unseen is None and unseen:
                mean_unseen = float(np.mean(list(unseen.values())))
            row["Mean unseen R²"] = float("nan") if mean_unseen is None else mean_unseen
            row["Unseen days"] = len(unseen)
        if "cer" in m:
            metric = _TOKEN_METRIC.get(str(m.get("task_key")), "CER")
            row[f"{metric} (pre-LM)"] = m["cer"]
            if "n_trials" in m:
                row["Test sentences"] = int(m["n_trials"])
            report = lm.get(str(key))
            if report is not None:
                if report.get("lm_wer") is not None:
                    row["WER (post-LM)"] = report["lm_wer"]
                if report.get("lm_char_cer") is not None and metric == "CER":
                    row["CER (post-LM)"] = report["lm_char_cer"]
        rows.append(row)
    return rows


def summary_table(result_or_results: Any) -> pd.DataFrame:
    """One row per dataset: seen-day test R², mean unseen R², and unseen-day count.

    Motor results give ``Seen-day test R²``, ``Mean unseen R²`` and ``Unseen days``.
    Language (sequence) results give the error rates the run has: ``CER (pre-LM)`` for
    handwriting, ``PER (pre-LM)`` for speech (greedy CTC decoding), plus
    ``WER (post-LM)`` and ``CER (post-LM)`` when the run was rescored with the language
    model. Floats are rounded to three decimals.

    Parameters
    ----------
    result_or_results : TrainResult, dict, or dict[str, TrainResult | dict]
        One result, its ``metrics`` dict, or ``{method name: result}``. With several
        methods the table gets a leading ``Method`` column.

    Returns
    -------
    pandas.DataFrame
    """
    if _is_single(result_or_results):
        frame = pd.DataFrame(_rows_for(result_or_results))
    else:
        from acorn.viz.palette import display_name

        parts = []
        for method, res in result_or_results.items():
            part = pd.DataFrame(_rows_for(res))
            part.insert(0, "Method", display_name(str(method)))
            parts.append(part)
        frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if frame.empty:
        raise ValueError("no per-dataset metrics found (expected R² or CER entries)")
    if "Dataset" in frame and (frame["Dataset"] == "").all():
        frame = frame.drop(columns="Dataset")
    float_cols = frame.select_dtypes("floating").columns
    frame[float_cols] = frame[float_cols].round(_DECIMALS)
    for col in ("Unseen days", "Test sentences"):
        if col in frame and frame[col].notna().all():
            frame[col] = frame[col].astype(int)
    return frame


@dataclass
class SentenceErrors:
    """Per-sentence errors of a language run on one dataset's test set.

    ``error`` is the greedy (pre-LM) per-sentence error rate: CER for handwriting,
    PER for speech (``metric`` names it); with ``post_lm=True`` it is the CER of the
    language-model output. ``wer`` is the per-sentence word error rate when sentence
    text is available. ``n_seen`` is the number of leading test sentences recorded on
    seen days (the rest are unseen days), or ``None`` when the dataset has no such
    boundary.
    """

    dataset_key: str
    task_key: str
    metric: str
    error: list[float]
    wer: list[float] | None
    references: list[str] | None
    decoded: list[str] | None
    n_seen: int | None
    post_lm: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.error)

    @property
    def mean_error(self) -> float:
        return float(np.mean(self.error)) if self.error else float("nan")

    def segment_means(self) -> dict[str, float]:
        """Mean error on seen and unseen sentences (empty when ``n_seen`` is unknown)."""
        if self.n_seen is None:
            return {}
        e: np.ndarray = np.asarray(self.error, dtype=float)
        out: dict[str, float] = {}
        if self.n_seen > 0:
            out["seen"] = float(e[: self.n_seen].mean())
        if self.n_seen < e.size:
            out["unseen"] = float(e[self.n_seen :].mean())
        return out


def _ids_to_text(ids: list[int], vocab: list[str], blank: int) -> str:
    return "".join(vocab[i] for i in ids if 0 <= i < len(vocab) and i != blank)


def _edit_distance(a: list[int], b: list[int]) -> int:
    from acorn.eval.sequence.ctc_probe import edit_distance

    return edit_distance(a, b)


# Seen-day test sentences of the chronological split (paper, Methods): the test set of each
# language dataset lists the seen-day test sentences first, then every unseen-day sentence.
_SEEN_TEST_SENTENCES = {"nlp10": 40, "speech24": 400, "speech45": 565}


def seen_sentence_count(dataset_key: str, data_dir: str | Path | None = None) -> int | None:
    """Number of leading test sentences recorded on seen days.

    Every language dataset lists its seen-day test sentences first and the unseen-day
    sentences after them. NLP21's count is derived from the dataset files; the other
    datasets use the counts of the paper's chronological split (NLP10 40, Speech24 400,
    Speech45 565). Returns ``None`` for other keys, or when the NLP21 files are not on disk.
    """
    key = normalize_dataset_key(dataset_key)
    if key in _SEEN_TEST_SENTENCES:
        return _SEEN_TEST_SENTENCES[key]
    if key != "nlp21":
        return None
    from acorn.data.sequence.loaders.nlp21 import (
        _SEED,
        _find_dir,
        _nlp21_sentences_with_borders,
    )
    from acorn.utils.constants import DATA_DIR

    root = Path(data_dir) if data_dir is not None else DATA_DIR / "nlp21"
    try:
        seen, _ = _nlp21_sentences_with_borders(_find_dir(root, _SEED), train=False, valid=True)
    except (OSError, ValueError, KeyError):
        return None
    return len(seen) or None


def _greedy_and_target_ids(bundle: Mapping[str, Any]) -> tuple[list[list[int]], list[list[int]]]:
    """Greedy-CTC token ids and target token ids of every test sentence of an export bundle."""
    import torch

    from acorn.eval.sequence import greedy_decode

    blank = int(bundle["blank_index"])
    hyps: list[list[int]] = []
    for logit in bundle["logits"]:
        t = torch.as_tensor(logit).unsqueeze(0)
        length = torch.tensor([t.shape[1]], dtype=torch.long)
        hyps.append([int(i) for i in greedy_decode(t, length, blank=blank)[0]])
    refs = [[int(i) for i in lab.tolist()] for lab in bundle["label_ids"]]
    return hyps, refs


def seen_unseen_errors(
    result: Any,
    *,
    n_seen: Mapping[str, int] | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Pre-LM error on the seen-day test set and on the unseen days, per dataset.

    Greedy CTC decoding of the exported test logits. Each error is pooled over the
    sentences of its group (edit operations divided by target tokens, the way
    ``result.metrics`` scores a whole test set), so ``all`` matches the headline CER/PER.

    Parameters
    ----------
    result : TrainResult
        A finished language run (:func:`acorn.train_model` with a sequence config).
    n_seen : dict[str, int], optional
        Override the number of leading seen-day test sentences per dataset key. By
        default the export's ``n_seen`` or the dataset's chronological split is used
        (see :func:`sentence_errors`).
    data_dir : str or Path, optional
        Dataset folder used to derive NLP21's boundary.

    Returns
    -------
    dict
        ``{dataset_key: {"metric": "CER" | "PER", "seen": float, "unseen": float,
        "all": float, "n_seen": int, "n_unseen": int}}``. ``seen`` and ``unseen`` are NaN
        when the seen/unseen boundary of a dataset is unknown.
    """
    export = (getattr(result, "plots", None) or {}).get("export") or {}
    sessions = export.get("sessions") or {}
    if not sessions:
        raise ValueError("result has no language export (train with a SequenceTrainConfig)")
    overrides = {normalize_dataset_key(k): int(v) for k, v in (n_seen or {}).items()}
    out: dict[str, dict[str, Any]] = {}
    for raw_key, bundle in sessions.items():
        key = normalize_dataset_key(str(raw_key))
        hyps, refs = _greedy_and_target_ids(bundle)
        edits = np.array([_edit_distance(h, r) for h, r in zip(hyps, refs, strict=True)], float)
        sizes = np.array([len(r) for r in refs], dtype=float)
        boundary = overrides.get(key, bundle.get("n_seen"))
        if boundary is None:
            boundary = seen_sentence_count(key, data_dir)
        nan = float("nan")
        seen = unseen = nan
        if boundary is not None:
            boundary = max(0, min(int(boundary), len(refs)))
            if boundary > 0:
                seen = float(edits[:boundary].sum() / max(sizes[:boundary].sum(), 1.0))
            if boundary < len(refs):
                unseen = float(edits[boundary:].sum() / max(sizes[boundary:].sum(), 1.0))
        out[key] = {
            "metric": _TOKEN_METRIC.get(str(bundle.get("task_key") or "nlp"), "CER"),
            "seen": seen,
            "unseen": unseen,
            "all": float(edits.sum() / max(sizes.sum(), 1.0)),
            "n_seen": 0 if boundary is None else boundary,
            "n_unseen": len(refs) - (0 if boundary is None else boundary),
        }
    return out


def sentence_errors(
    result: Any,
    dataset_key: str,
    *,
    post_lm: bool = False,
    n_seen: int | None = None,
    data_dir: str | Path | None = None,
) -> SentenceErrors:
    """Per-sentence errors, decoded text and the seen/unseen boundary of a language run.

    Greedy CTC decoding of the exported test logits (``result.plots["export"]``).

    Parameters
    ----------
    result : TrainResult
        A finished language run (:func:`acorn.train_model` with a sequence config).
    dataset_key : str
        ``"nlp21"``, ``"speech24"``, ...
    post_lm : bool, optional
        Use the language-model output stored on the export (``export["lm"]``) instead
        of greedy decoding. Raises ``ValueError`` when the run was not LM-rescored.
    n_seen : int, optional
        Override the number of leading seen-day test sentences. By default it is read
        from the export (``n_seen`` key) or derived from the dataset files.
    data_dir : str or Path, optional
        Dataset folder used to derive the boundary (default: ``<ACORN_DATA_DIR>/nlp21``).

    Returns
    -------
    SentenceErrors
    """
    key = normalize_dataset_key(dataset_key)
    export = (getattr(result, "plots", None) or {}).get("export") or {}
    bundle = (export.get("sessions") or {}).get(key)
    if not bundle:
        raise ValueError(f"result has no language export for {dataset_key!r}")
    task_key = str(bundle.get("task_key") or "nlp")
    vocab = [str(t) for t in bundle["vocab"]]
    blank = int(bundle["blank_index"])
    transcripts = [str(t) for t in bundle.get("transcripts") or ()] or None
    boundary = n_seen if n_seen is not None else bundle.get("n_seen")
    if boundary is None:
        boundary = seen_sentence_count(key, data_dir)
    n_total = len(bundle["logits"])
    if boundary is not None:
        boundary = max(0, min(int(boundary), n_total))

    if post_lm:
        report = _lm_by_session(result).get(key) or (export.get("lm") or {})
        decoded = [str(t) for t in report.get("decoded") or ()]
        if not decoded:
            raise ValueError("result has no language-model output; rescore it first")
        refs = [str(t) for t in report.get("transcripts") or ()] or transcripts
        return SentenceErrors(
            dataset_key=key,
            task_key=task_key,
            metric="CER",
            error=[float(v) for v in report["lm_cer_by_sentence"]],
            wer=[float(v) for v in report["lm_wer_by_sentence"]],
            references=refs,
            decoded=decoded,
            n_seen=boundary,
            post_lm=True,
        )

    hyp_ids, labels = _greedy_and_target_ids(bundle)
    if task_key == "speech":
        # Speech tokens are phonemes: score and show phoneme sequences (PER), not the
        # English transcripts, which the phoneme string cannot be compared with.
        names = [str(v) for v in vocab]
        return SentenceErrors(
            dataset_key=key,
            task_key=task_key,
            metric="PER",
            error=[
                _edit_distance(h, ref) / max(len(ref), 1)
                for h, ref in zip(hyp_ids, labels, strict=True)
            ],
            wer=None,
            references=[" ".join(names[i] for i in ref if i != blank) for ref in labels],
            decoded=[" ".join(names[i] for i in h if 0 <= i < len(names)) for h in hyp_ids],
            n_seen=boundary,
            extras={"sentences": transcripts},
        )
    decoded_text = [_ids_to_text(h, vocab, blank) for h in hyp_ids]

    wer: list[float] | None = None
    if transcripts is not None:
        if len(transcripts) != len(decoded_text):
            raise ValueError(
                f"{key}: {len(decoded_text)} decoded sentences but {len(transcripts)} transcripts"
            )
        from acorn.lm.scoring import sentence_error_rates

        wer, error = sentence_error_rates(decoded_text, transcripts, task_key)
    else:
        error = [
            _edit_distance(h, ref) / max(len(ref), 1)
            for h, ref in zip(hyp_ids, labels, strict=True)
        ]
    return SentenceErrors(
        dataset_key=key,
        task_key=task_key,
        metric=_TOKEN_METRIC.get(task_key, "CER"),
        error=[float(v) for v in error],
        wer=[float(v) for v in wer] if wer is not None else None,
        references=transcripts,
        decoded=decoded_text,
        n_seen=boundary,
    )
