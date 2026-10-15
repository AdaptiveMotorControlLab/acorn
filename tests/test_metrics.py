"""Metrics on hand-computable cases: R², edit distance, CER / WER and greedy CTC decoding."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from acorn.eval.sequence.ctc_probe import corpus_cer, greedy_decode
from acorn.eval.sequence.ctc_probe import edit_distance as ctc_edit_distance
from acorn.eval.windowed import evaluate_r2
from acorn.lm.metrics import char_cer, corpus_error_rate, wer
from acorn.lm.metrics import edit_distance as lm_edit_distance

CPU = torch.device("cpu")


# --------------------------------------------------------------------------- R²


class _IdentityEncoder(nn.Module):
    def forward(self, x, lengths):
        return x, lengths


class _FunctionDecoder(nn.Module):
    """Decoder defined by a plain function of the embeddings."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, embs, lengths=None):
        return self.fn(embs)


def _r2(y: torch.Tensor, predict, window_size: int = 50) -> float:
    """R² of ``predict(x)`` against ``y``, with the data passed through ``evaluate_r2``."""
    return evaluate_r2(
        _IdentityEncoder(), _FunctionDecoder(predict), y.clone(), y, CPU, window_size=window_size
    )


def _targets(n_bins: int = 200, n_labels: int = 2, scale: float = 0.5) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    return scale * torch.randn(n_bins, n_labels, generator=generator)


def test_r2_of_a_perfect_predictor_is_one():
    y = _targets()
    assert _r2(y, lambda embs: embs) == pytest.approx(1.0, abs=1e-6)


def test_r2_of_the_mean_predictor_is_zero():
    y = _targets()
    mean = y.mean(dim=0)
    assert _r2(y, lambda embs: mean.expand_as(embs)) == pytest.approx(0.0, abs=1e-6)


def test_r2_of_a_constant_offset_is_negative_and_matches_the_formula():
    y = _targets(scale=0.5)
    offset = 1.0
    r2 = _r2(y, lambda embs: embs + offset)
    # R² = 1 - sum((y - pred)^2) / sum((y - mean(y))^2) = 1 - offset^2 / var(y), per label.
    expected = float((1.0 - offset**2 / y.var(dim=0, unbiased=False)).mean())
    assert r2 < 0
    assert r2 == pytest.approx(expected, rel=1e-4)


def test_r2_averages_labels_uniformly():
    y = _targets(n_labels=2)
    mean = y.mean(dim=0)

    def first_label_perfect_second_label_mean(embs):
        out = mean.expand_as(embs).clone()
        out[..., 0] = embs[..., 0]
        return out

    assert _r2(y, first_label_perfect_second_label_mean) == pytest.approx(0.5, abs=1e-6)


def test_r2_is_nan_when_no_window_fits():
    y = _targets(n_bins=30)
    assert math.isnan(_r2(y, lambda embs: embs, window_size=50))


def test_r2_is_nan_for_non_finite_predictions():
    y = _targets()
    assert math.isnan(_r2(y, lambda embs: embs * float("nan")))


# ------------------------------------------------------------------ edit distance


@pytest.mark.parametrize("edit_distance", [lm_edit_distance, ctc_edit_distance])
@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("kitten", "sitting", 3),  # two substitutions and one insertion
        ("abc", "abc", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("abc", "cba", 2),
    ],
)
def test_edit_distance_hand_cases(edit_distance, a, b, expected):
    assert edit_distance(list(a), list(b)) == expected
    assert edit_distance(list(b), list(a)) == expected


def test_edit_distance_works_on_words_as_well_as_characters():
    assert lm_edit_distance("the cat sat".split(), "the dog sat down".split()) == 2


# ------------------------------------------------------------------------ CER, WER


def test_cer_is_the_edit_distance_over_reference_length():
    assert char_cer(["abd"], ["abc"]) == pytest.approx(1 / 3)
    assert char_cer(["ab"], ["abc"]) == pytest.approx(1 / 3)
    assert char_cer(["abc"], ["abc"]) == 0.0


def test_cer_is_a_global_ratio_not_a_mean_of_per_sentence_rates():
    hypotheses = ["a", "bcd"]
    references = ["ab", "bcd"]
    # 1 edit over 5 reference characters; the per-sentence mean would be (0.5 + 0) / 2 = 0.25.
    assert char_cer(hypotheses, references) == pytest.approx(1 / 5)


def test_cer_can_exceed_one_when_the_hypothesis_is_much_longer():
    assert char_cer(["abcd"], ["a"]) == pytest.approx(3.0)


def test_wer_counts_whole_word_edits():
    reference = [["the", "cat", "sat", "down"]]
    assert wer([["the", "cat", "sat", "down"]], reference) == 0.0
    assert wer([["the", "cat", "sat"]], reference) == pytest.approx(1 / 4)  # one deletion
    assert wer([["the", "dog", "sat", "down"]], reference) == pytest.approx(1 / 4)  # substitution
    assert wer([["the", "cat", "sat", "down", "now"]], reference) == pytest.approx(1 / 4)


def test_wer_and_cer_differ_on_the_same_pair():
    hypothesis, reference = "the cat sat", "the car sat"
    assert wer([hypothesis.split()], [reference.split()]) == pytest.approx(1 / 3)
    assert char_cer([hypothesis], [reference]) == pytest.approx(1 / 11)


def test_empty_references_give_a_zero_rate_instead_of_dividing_by_zero():
    assert corpus_error_rate([[]], [[]]) == 0.0
    assert corpus_error_rate([], []) == 0.0


def test_corpus_error_rate_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="length mismatch"):
        corpus_error_rate([["a"]], [["a"], ["b"]])


def test_ctc_corpus_cer_agrees_with_the_text_cer():
    vocab = {ch: i for i, ch in enumerate("abcd", start=1)}
    hypotheses, references = ["abd", "dd"], ["abc", "dcd"]
    as_ids = lambda texts: [[vocab[ch] for ch in text] for text in texts]  # noqa: E731
    assert corpus_cer(as_ids(hypotheses), as_ids(references)) == pytest.approx(
        char_cer(hypotheses, references)
    )


# --------------------------------------------------------------- greedy CTC decoding


def _logits(frames: list[int], n_classes: int = 6) -> torch.Tensor:
    """(1, T, n_classes) logits whose argmax is ``frames`` frame by frame."""
    out = torch.full((1, len(frames), n_classes), -5.0)
    out[0, torch.arange(len(frames)), torch.tensor(frames)] = 5.0
    return out


def _decode(frames: list[int], blank: int = 0, length: int | None = None) -> list[int]:
    lengths = torch.tensor([len(frames) if length is None else length])
    return greedy_decode(_logits(frames), lengths, blank=blank)[0]


def test_greedy_ctc_collapses_repeated_labels():
    assert _decode([1, 1, 1, 2, 2]) == [1, 2]


def test_greedy_ctc_drops_blanks():
    assert _decode([0, 1, 0, 0, 2, 0]) == [1, 2]
    assert _decode([0, 0, 0]) == []


def test_greedy_ctc_keeps_a_repeated_label_that_a_blank_separates():
    assert _decode([1, 1, 0, 1, 2, 2, 0, 0, 3]) == [1, 1, 2, 3]


def test_greedy_ctc_honours_the_blank_index():
    assert _decode([2, 2, 1, 1], blank=2) == [1]
    assert _decode([0, 0, 1], blank=2) == [0, 1]  # class 0 is an ordinary label here


def test_greedy_ctc_ignores_padding_beyond_the_sequence_length():
    frames = [1, 2, 5, 5, 5]  # class 5 only appears in the padded tail
    assert _decode(frames, length=2) == [1, 2]


def test_greedy_ctc_decodes_each_item_of_a_batch_with_its_own_length():
    logits = torch.cat([_logits([1, 1, 2, 0]), _logits([3, 0, 3, 3])])
    decoded = greedy_decode(logits, torch.tensor([3, 4]), blank=0)
    assert decoded == [[1, 2], [3, 3]]
