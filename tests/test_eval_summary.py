"""summary_table, sentence_errors and evaluate_robustness on small synthetic runs."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from acorn.eval import (
    evaluate_robustness,
    seen_sentence_count,
    seen_unseen_errors,
    sentence_errors,
    summary_table,
)
from acorn.eval.decoder_probe import train_session_decoder
from acorn.models.decoder_base import BaseGRUDecoder
from acorn.models.multi_session import MultiSessionModel
from acorn.train.result import TrainResult


def _row(seen, unseen):
    return {
        "r2_train": 0.9,
        "r2_seen_test": seen,
        "r2_unseen": unseen,
        "r2_mean_unseen": float(np.mean(list(unseen.values()))) if unseen else float("nan"),
        "r2_all_days": 0.5,
    }


def test_summary_table_motor_metrics_dict():
    metrics = {
        "mode": "multi",
        "per_dataset": {
            "iw_j": _row(0.81234, {1: 0.5, 2: 0.7}),
            "co_m": _row(0.6, {1: 0.40001, 2: 0.2, 3: 0.3}),
        },
    }
    table = summary_table(metrics)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["Dataset", "Seen-day test R²", "Mean unseen R²", "Unseen days"]
    assert list(table["Dataset"]) == ["IW-J", "CO-M"]
    assert table.loc[0, "Seen-day test R²"] == 0.812
    assert table.loc[0, "Mean unseen R²"] == 0.6
    assert list(table["Unseen days"]) == [2, 3]


def test_summary_table_accepts_results_and_metrics_dicts_as_methods():
    metrics = {
        "per_dataset": {
            "iw_j": {"r2_seen_test": 0.5, "r2_unseen": {"1": 0.25}, "r2_mean_unseen": 0.25}
        }
    }
    result = TrainResult(model=None, metrics=metrics)
    table = summary_table({"acorn": result, "CEBRA": metrics})
    assert list(table["Method"]) == ["ACORN", "CEBRA"]
    assert list(table["Dataset"]) == ["IW-J", "IW-J"]
    assert list(table["Seen-day test R²"]) == [0.5, 0.5]


def test_summary_table_single_session_row_has_no_dataset_column():
    table = summary_table(_row(0.4, {}))
    assert "Dataset" not in table.columns
    assert table.loc[0, "Unseen days"] == 0


def test_summary_table_language_metrics():
    metrics = {
        "mode": "sequence",
        "per_dataset": {
            "nlp21": {"task_key": "nlp", "cer": 0.123456, "n_trials": 120},
            "speech24": {"task_key": "speech", "cer": 0.3, "n_trials": 50},
        },
    }
    result = TrainResult(
        model=None,
        metrics=metrics,
        plots={
            "export": {
                "lm": {"sessions": [{"session_key": "nlp21", "lm_wer": 0.2, "lm_char_cer": 0.05}]}
            }
        },
    )
    table = summary_table(result)
    assert list(table["Dataset"]) == ["NLP21", "Speech24"]
    assert table.loc[0, "CER (pre-LM)"] == 0.123
    assert table.loc[1, "PER (pre-LM)"] == 0.3
    assert table.loc[0, "WER (post-LM)"] == 0.2
    assert math.isnan(table.loc[1, "WER (post-LM)"])


def test_summary_table_rejects_empty():
    with pytest.raises(ValueError, match="no per-dataset metrics"):
        summary_table({"mode": "multi", "per_dataset": {}})


def test_sentence_errors_from_logits_export():
    vocab = ["<BLANK>", "a", "b", " "]

    # logits that decode to "ab" and "ba" (argmax per frame, CTC collapse)
    def logits_for(ids):
        out = torch.full((len(ids), 4), -5.0)
        for t, i in enumerate(ids):
            out[t, i] = 5.0
        return out

    bundle = {
        "logits": [logits_for([1, 0, 2]), logits_for([2, 0, 1])],
        "label_ids": [torch.tensor([1, 2]), torch.tensor([1, 2])],
        "input_lengths": torch.tensor([3, 3]),
        "task_key": "nlp",
        "vocab": vocab,
        "blank_index": 0,
        "transcripts": ["ab", "ab"],
    }
    result = TrainResult(model=None, plots={"export": {"sessions": {"nlp21": bundle}}})
    rep = sentence_errors(result, "NLP21", n_seen=1)
    assert rep.decoded == ["ab", "ba"]
    assert rep.metric == "CER"
    assert rep.error[0] == 0.0 and rep.error[1] == 1.0
    assert rep.n_seen == 1
    assert rep.segment_means() == {"seen": 0.0, "unseen": 1.0}
    assert rep.wer is not None and len(rep.wer) == 2
    with pytest.raises(ValueError, match="no language export"):
        sentence_errors(result, "speech24")
    with pytest.raises(ValueError, match="language-model output"):
        sentence_errors(result, "nlp21", post_lm=True)


def _tiny_run():
    torch.manual_seed(0)
    model = MultiSessionModel(hidden_dim=16, embedding_dim=8)
    model.add_session("iw_j", num_neurons=12, n_labels=2, use_smooth=False)
    train_x, train_y = torch.randn(256, 12), torch.randn(256, 2)
    decoder = train_session_decoder(
        model,
        "iw_j",
        train_x,
        train_y,
        n_labels=2,
        device=torch.device("cpu"),
        n_steps=3,
        seed=0,
        use_val_checkpoint=False,
        decoder_cls=BaseGRUDecoder,
        embedding_dim=8,
        window_size=64,
    )
    model.set_session_decoder("iw_j", decoder)
    return TrainResult(model=model, decoders={"iw_j": decoder}), model, decoder


def test_evaluate_robustness_tiny_model():
    result, model, decoder = _tiny_run()
    x, y = torch.randn(192, 12), torch.randn(192, 2)
    flags = [p.requires_grad for p in model.parameters()]
    out = evaluate_robustness(result, "IW-J", data=(x, y), steps=2, seed=1)
    assert set(out) == {"dataset", "clean", "gaussian", "pgd", "sigma", "eps", "steps"}
    assert out["dataset"] == "iw_j"
    assert (out["sigma"], out["eps"]) == (0.75, 0.5)  # paper defaults
    for k in ("clean", "gaussian", "pgd"):
        assert math.isfinite(out[k])
    assert out["clean"] >= out["pgd"] - 1.0  # sanity: scores are R², bounded above by 1
    assert out["clean"] <= 1.0
    # the evaluation leaves the model as it found it
    assert [p.requires_grad for p in model.parameters()] == flags
    assert out == evaluate_robustness(result, "iw_j", data=(x, y), steps=2, seed=1)
    with pytest.raises(KeyError, match="no fitted decoder"):
        evaluate_robustness(result, "co_m", data=(x, y))


def _ctc_bundle(task_key, vocab, decoded, targets):
    """Export bundle whose greedy CTC decoding is ``decoded`` (one id list per sentence)."""

    def logits_for(ids):
        out = torch.full((2 * len(ids) + 1, len(vocab)), -5.0)
        for t in range(out.shape[0]):
            out[t, 0] = 5.0  # blank between the tokens
        for k, i in enumerate(ids):
            out[2 * k + 1, i] = 9.0
        return out

    return {
        "logits": [logits_for(ids) for ids in decoded],
        "label_ids": [torch.tensor(ids) for ids in targets],
        "input_lengths": torch.tensor([2 * len(ids) + 1 for ids in decoded]),
        "task_key": task_key,
        "vocab": vocab,
        "blank_index": 0,
    }


def test_seen_unseen_errors_pools_per_group_and_matches_boundaries():
    # three sentences of two tokens each; the first one is a seen-day sentence
    bundle = _ctc_bundle(
        "nlp",
        ["<BLANK>", "a", "b"],
        decoded=[[1, 2], [1, 1], [2, 2]],
        targets=[[1, 2], [1, 2], [1, 2]],
    )
    result = TrainResult(model=None, plots={"export": {"sessions": {"nlp21": bundle}}})
    out = seen_unseen_errors(result, n_seen={"NLP21": 1})
    row = out["nlp21"]
    assert row["metric"] == "CER"
    assert row["seen"] == 0.0
    assert row["unseen"] == pytest.approx(2 / 4)  # one substitution per sentence, 4 tokens
    assert row["all"] == pytest.approx(2 / 6)
    assert (row["n_seen"], row["n_unseen"]) == (1, 2)
    with pytest.raises(ValueError, match="no language export"):
        seen_unseen_errors(TrainResult(model=None))


def test_seen_unseen_errors_default_boundary_and_unknown_dataset():
    vocab = ["<BLANK>", "AA", "B"]
    speech = _ctc_bundle("speech", vocab, [[1, 2]] * 3, [[1, 2]] * 3)
    other = _ctc_bundle("nlp", vocab, [[1, 2]] * 3, [[1, 2]] * 3)
    result = TrainResult(
        model=None, plots={"export": {"sessions": {"speech24": speech, "x": other}}}
    )
    out = seen_unseen_errors(result)
    # Speech24's seen-day count (400) exceeds this toy test set: everything is seen
    assert out["speech24"]["metric"] == "PER"
    assert out["speech24"]["n_seen"] == 3 and math.isnan(out["speech24"]["unseen"])
    # an unknown dataset has no boundary: only the pooled error is available
    assert math.isnan(out["x"]["seen"]) and out["x"]["all"] == 0.0


def test_sentence_errors_speech_scores_phonemes_not_text():
    vocab = ["<BLANK>", "AA", "B", "SIL"]
    bundle = _ctc_bundle("speech", vocab, [[1, 2, 3], [1, 3]], [[1, 2, 3], [1, 2, 3]])
    bundle["transcripts"] = ["a b", "a b"]
    result = TrainResult(model=None, plots={"export": {"sessions": {"speech24": bundle}}})
    rep = sentence_errors(result, "speech24", n_seen=1)
    assert rep.metric == "PER"
    assert rep.references == ["AA B SIL", "AA B SIL"]
    assert rep.decoded == ["AA B SIL", "AA SIL"]
    assert rep.error == [0.0, pytest.approx(1 / 3)]
    assert rep.wer is None
    assert rep.extras["sentences"] == ["a b", "a b"]


def test_seen_sentence_count_follows_the_paper_split():
    assert [seen_sentence_count(k) for k in ("nlp10", "speech24", "speech45")] == [40, 400, 565]
    assert seen_sentence_count("Speech24") == 400  # paper names work
    assert seen_sentence_count("iw_j") is None


def test_nlp21_seen_sentence_count_boundary():
    repo_data = Path(__file__).resolve().parents[1] / "data" / "nlp21"
    count = seen_sentence_count("nlp21", data_dir=repo_data)
    if count is None:
        pytest.skip("NLP21 data is not on disk")
    assert count == 109
