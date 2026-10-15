"""Export hook, named metrics dict and temporary Kaldi job cleanup (Docker mocked)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from acorn.data.sequence.collate import SequenceSession, SequenceSplit
from acorn.eval.sequence.export import export_all_sessions
from acorn.lm.runtime import rescore_export
from acorn.train.sequence.config import SequenceTrainConfig
from tests._helpers import NLP_VOCAB, patch_runtime_success, write_export


class _DummyModel:
    def eval(self):
        return self

    def __call__(self, x, x_len, session_key):
        t = x.shape[1]
        logits = x.new_zeros(x.shape[0], t, 32)
        logits[..., 1] = 1.0
        return logits, x_len


def _session():
    split = SequenceSplit(
        features=[np.zeros((2, 4), np.float32)],
        labels=[np.array([1])],
    )
    return SequenceSession(
        session_key="nlp21",
        task_key="nlp",
        use_smooth=False,
        n_features=4,
        num_classes=32,
        vocab=tuple(NLP_VOCAB),
        blank_index=0,
        train=split,
        validation=split,
        test=split,
    )


def test_sequence_train_config_forbids_use_lm():
    with pytest.raises(ValidationError):
        SequenceTrainConfig(dataset_keys=["nlp21"], use_lm=True)


@pytest.mark.parametrize(
    ("session_keys", "per_session"),
    [
        (("nlp21",), False),
        (("nlp21", "nlp10"), True),  # several sessions keep their names
    ],
)
def test_mocked_rescore_export_returns_named_metrics(
    monkeypatch, tmp_path, session_keys, per_session
):
    export_dir = write_export(tmp_path / "run", session_keys=session_keys)
    (export_dir / "metrics.json").write_text(json.dumps({"cer_mean": 0.4, "mode": "sequence"}))
    job_dirs: list[Path] = []
    patch_runtime_success(monkeypatch, tmp_path, job_dirs)
    report = rescore_export(export_dir, assume_yes=True, host_ram_bytes=72 * 1024**3)
    n = len(session_keys)
    assert isinstance(report, dict)
    assert "wer" not in report  # the metrics are named: ngram_wer / lm_wer
    expected = {key: 0.0 for key in session_keys} if per_session else 0.0
    assert report["ngram_wer"] == expected
    assert report["lm_wer"] == expected
    assert report["lm_wer_by_sentence"] == [0.0] * n
    assert report["lm_cer_by_sentence"] == [0.0] * n
    assert report["decoded"] == ["she was."] * n
    assert report["transcripts"] == ["she was."] * n
    if per_session:
        assert len(report["sessions"]) == n
    assert not (export_dir / "lm_metrics.json").exists()
    metrics = json.loads((export_dir / "metrics.json").read_text())
    assert metrics["cer_mean"] == 0.4  # the run's own metrics are left alone
    assert "wer" not in metrics
    assert job_dirs
    assert all(not p.exists() for p in job_dirs)  # the temporary Kaldi job is cleaned up


def test_export_all_sessions_use_lm_returns_lm_key(monkeypatch, tmp_path):
    job_dirs: list[Path] = []
    patch_runtime_success(monkeypatch, tmp_path, job_dirs)
    monkeypatch.setattr(
        "acorn.eval.sequence.export.collect_test_transcripts",
        lambda *a, **k: ["she was."],
    )
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)  # an export written to a relative path would land here
    result = export_all_sessions(
        _DummyModel(),
        {"nlp21": _session()},
        torch.device("cpu"),
        use_lm=True,
        assume_yes=True,
    )
    assert "ngram_wer" in result["lm"]
    assert "nlp21" in result["sessions"]
    assert not list(work.iterdir())
    assert all(not p.exists() for p in job_dirs)
