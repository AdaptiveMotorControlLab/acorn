"""A language run held in memory: export its output, rescore it, score each stage (CPU, mocked LM)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import acorn
from acorn.data.sequence.collate import SequenceSession, SequenceSplit
from acorn.eval import export_logits, lm_scores, summary_table
from acorn.lm import rescore_result
from tests._helpers import NLP_VOCAB, patch_runtime_success

BLANK = 0


class _Model:
    """Emits the class ``1`` (the space symbol) in every time bin."""

    def eval(self):
        return self

    def parameters(self):
        return iter([torch.zeros(1)])

    def __call__(self, x, x_len, session_key):
        logits = x.new_zeros(x.shape[0], x.shape[1], len(NLP_VOCAB))
        logits[..., 1] = 1.0
        return logits, x_len


def _session(key="nlp21"):
    split = SequenceSplit(features=[np.zeros((2, 4), np.float32)], labels=[np.array([1])])
    return SequenceSession(
        session_key=key,
        task_key="nlp",
        use_smooth=False,
        n_features=4,
        num_classes=len(NLP_VOCAB),
        vocab=tuple(NLP_VOCAB),
        blank_index=BLANK,
        train=split,
        validation=split,
        test=split,
    )


def _logits_for(text: str) -> torch.Tensor:
    """Per-bin scores whose greedy CTC decoding is ``text`` (blank between repeated letters)."""
    ids: list[int] = []
    for ch in text.replace(" ", ">"):  # the vocabulary writes a space as ">"
        i = NLP_VOCAB.index(ch)
        if ids and ids[-1] == i:
            ids.append(BLANK)
        ids.append(i)
    logits = torch.zeros(len(ids), len(NLP_VOCAB))
    logits[torch.arange(len(ids)), torch.tensor(ids)] = 5.0
    return logits


def _exported(decoded: list[str], references: list[str], *, lm: dict | None = None):
    """A result whose export decodes (greedily) to ``decoded``; ``lm`` is the stored LM report."""
    bundle = {
        "logits": [_logits_for(t) for t in decoded],
        "input_lengths": torch.tensor([len(_logits_for(t)) for t in decoded]),
        "label_ids": [torch.tensor([1]) for _ in decoded],
        "dataset_key": "nlp21",
        "task_key": "nlp",
        "session_key": "nlp21",
        "vocab": NLP_VOCAB,
        "blank_index": BLANK,
        "transcripts": references,
    }
    export = {"schema": "acorn.ctc_export.v1.1", "sessions": {"nlp21": bundle}}
    if lm is not None:
        export["lm"] = lm
    return acorn.TrainResult(model=_Model(), plots={"export": export})


def test_export_logits_stores_the_export_on_the_result(monkeypatch):
    monkeypatch.setattr(
        "acorn.eval.sequence.export.collect_test_transcripts", lambda *a, **k: ["she was."]
    )
    result = acorn.TrainResult(model=_Model())
    for sessions in ({"nlp21": _session()}, _session()):  # a dict, or one session
        payload = export_logits(result, sessions, device=torch.device("cpu"))
        assert result.plots["export"] is payload
        bundle = payload["sessions"]["nlp21"]
        assert len(bundle["logits"]) == 1 and bundle["transcripts"] == ["she was."]
        assert bundle["logits"][0].shape == (2, len(NLP_VOCAB))


def test_the_model_device_is_used_when_none_is_given(monkeypatch):
    monkeypatch.setattr("acorn.eval.sequence.export.collect_test_transcripts", lambda *a, **k: None)
    result = acorn.TrainResult(model=_Model())
    export_logits(result, _session())
    assert "transcripts" not in result.plots["export"]["sessions"]["nlp21"]


def test_rescore_result_stores_the_report_and_the_ngram_sentences(monkeypatch, tmp_path):
    patch_runtime_success(monkeypatch, tmp_path, [])
    monkeypatch.setattr(
        "acorn.eval.sequence.export.collect_test_transcripts", lambda *a, **k: ["she was."]
    )
    result = acorn.TrainResult(
        model=_Model(),
        metrics={"per_dataset": {"nlp21": {"cer": 0.5, "task_key": "nlp", "n_trials": 1}}},
    )
    export_logits(result, _session(), device=torch.device("cpu"))
    report = rescore_result(result, assume_yes=True, host_ram_bytes=72 * 1024**3)
    assert result.plots["export"]["lm"] is report
    assert report["ngram_decoded"] == ["she was."]
    assert report["decoded"] == ["she was."]
    assert summary_table(result).loc[0, "WER (post-LM)"] == 0.0


def test_rescore_result_needs_an_export():
    with pytest.raises(ValueError, match="export_logits"):
        rescore_result(acorn.TrainResult(model=_Model()))


def test_lm_scores_pool_every_stage_over_seen_and_unseen_sentences():
    refs = ["she was", "he is", "we go", "it ran"]
    greedy = ["she wos", "he is", "we go", "it rn"]  # 1 error in 7 chars for the 1st
    ngram = ["she was", "he is", "we go", "it rin"]
    post = ["she was", "he is", "we go", "it ran"]
    lm = {"decoded": post, "ngram_decoded": ngram, "transcripts": refs}
    table = lm_scores(_exported(greedy, refs, lm=lm), n_seen=2)
    assert list(table["Stage"]) == [
        "Pre-LM (decoder only)",
        "n-gram LM",
        "Post-LM (n-gram + neural LM)",
    ]
    assert list(table.columns[1:]) == [
        "Seen WER",
        "Unseen WER",
        "All WER",
        "Seen CER",
        "Unseen CER",
        "All CER",
    ]
    pre, gram, final = (table.iloc[i] for i in range(3))
    # Pre-LM: seen = 1 wrong word of 4 words, 1 wrong character of 12 characters.
    assert (pre["Seen WER"], pre["Seen CER"]) == (0.25, round(1 / 12, 3))
    assert pre["Unseen WER"] == 0.25  # "it rn" misses one of the 4 words "we go it ran"
    assert gram["Seen WER"] == 0.0 and gram["Unseen WER"] == 0.25
    assert (final[["Seen WER", "Unseen WER", "All WER", "All CER"]] == 0.0).all()


def test_lm_scores_name_the_methods_and_follow_the_stored_report():
    refs = ["she was", "he is"]
    lm = {"decoded": ["she was", "he is"], "transcripts": refs}  # no n-gram sentences stored
    runs = {
        "acorn": _exported(["she was", "he is"], refs, lm=lm),
        "cebra": _exported(["x"] * 2, refs, lm=lm),
    }
    table = lm_scores(runs, n_seen=1)
    assert list(table["Method"]) == ["ACORN"] * 2 + ["CEBRA"] * 2
    assert list(table["Stage"]) == ["Pre-LM (decoder only)", "Post-LM (n-gram + neural LM)"] * 2


def test_lm_scores_agree_with_the_language_model_report():
    refs = ["she was.", "he is not?"]
    decoded = ["she was.", "he is nat?"]
    from acorn.lm.scoring import score_lm_metrics

    wer, cer = score_lm_metrics(decoded, refs, "nlp")
    lm = {"decoded": decoded, "transcripts": refs, "lm_wer": wer, "lm_char_cer": cer}
    result = _exported(["a", "b"], refs, lm=lm)
    final = lm_scores(result, n_seen=1).iloc[-1]
    assert final["All WER"] == round(wer, 3) and final["All CER"] == round(cer, 3)


def test_lm_scores_report_clear_errors():
    refs = ["she was"]
    with pytest.raises(ValueError, match="rescore_result"):
        lm_scores(_exported(["she was"], refs), n_seen=1)
    speech = _exported(["a"], refs, lm={"decoded": ["a"]})
    speech.plots["export"]["sessions"]["nlp21"]["task_key"] = "speech"
    with pytest.raises(ValueError, match="handwriting"):
        lm_scores(speech, n_seen=1)
