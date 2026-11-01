"""Host WER/CER on n-best strings; mix formula."""

from __future__ import annotations

import pytest

from acorn.lm.nbest import Hypothesis, NBest
from acorn.lm.presets import original_preset
from acorn.lm.scoring import (
    comparability_for,
    first_best_text,
    mix_scores,
    score_ngram_metrics,
    sentence_error_rates,
)


def test_first_best_is_index_zero_not_min_acoustic():
    trial = [
        Hypothesis(text=" worse ", acoustic_score=0.0, ngram_score=0.0),
        Hypothesis(text=" better ", acoustic_score=-5.0, ngram_score=0.0),
    ]
    assert first_best_text(trial) == "worse"


def test_ngram_metrics_use_first_best():
    nbest = NBest(
        session_key="nlp10",
        task_key="nlp",
        trials=[
            [
                Hypothesis(text=" she > was .", acoustic_score=0.0, ngram_score=0.0),
                Hypothesis(text=" they > were .", acoustic_score=-9.0, ngram_score=0.0),
            ]
        ],
    )
    wer_first, _ = score_ngram_metrics(nbest, ["she>was~"], "nlp")
    nbest.trials[0] = list(reversed(nbest.trials[0]))
    wer_if_resorted, _ = score_ngram_metrics(nbest, ["she>was~"], "nlp")
    assert wer_first == 0.0
    assert wer_if_resorted == 2 / 3


def test_sentence_error_rates_match_normalized_tokens():
    wer_list, cer_list = sentence_error_rates(
        ["she was.", "they were."],
        ["she>was~", "she>was~"],
        "nlp",
    )
    assert wer_list[0] == 0.0
    assert cer_list[0] == 0.0
    assert wer_list[1] == 2 / 3
    assert cer_list[1] > 0.0
    glued, _ = sentence_error_rates(
        ["they were."],
        ["she>was~"],
        "nlp",
        detach_punct=False,
    )
    assert glued == [1.0]


def test_nlp_words_treat_punctuation_as_own_tokens():
    from acorn.lm.normalize import words

    assert words("figures?", "nlp") == ["figures", "?"]
    assert words("cases, say, for musical instruments?", "nlp") == [
        "cases",
        ",",
        "say",
        ",",
        "for",
        "musical",
        "instruments",
        "?",
    ]
    assert words("revulsion in the desert.", "nlp") == [
        "revulsion",
        "in",
        "the",
        "desert",
        ".",
    ]
    assert words("don't speak", "nlp") == ["don't", "speak"]
    assert words("she>was~", "nlp") == ["she", "was", "."]
    assert words("figures?", "nlp", detach_punct=False) == ["figures?"]
    assert words("she>was~", "nlp", detach_punct=False) == ["she", "was."]


def test_mix_alpha_one_ignores_ngram():
    hyps = [
        Hypothesis("bad", acoustic_score=0.0, ngram_score=100.0),
        Hypothesis("good", acoustic_score=0.0, ngram_score=-100.0),
    ]
    text, _conf = mix_scores(hyps, [0.0, 10.0], alpha=1.0, acoustic_scale=0.5)
    assert text == "good"


def test_paper_comparable_false_for_nlp_hf():
    ok, tag = comparability_for(original_preset("nlp"), neural_ran=True)
    assert ok is False
    assert tag == "recipe_match_only"


def test_paper_comparable_true_only_speech_5gram_opt():
    ok, tag = comparability_for(original_preset("speech"), neural_ran=True)
    assert ok is True
    assert tag == "fan_speech_lm_stack"


def _speech_reference(s: str) -> str:
    s = s.replace("- ", " ").lower()
    s = s.replace("--", "").lower()
    s = s.replace(" '", "'").lower()
    s = s.strip()
    return " ".join([w for w in s.split() if w != ""])


def _nlp_reference(s: str) -> str:
    t = s.replace(">", " ")
    t = t.replace("~", ".")
    t = t.replace("#", "")
    s = t.strip()
    return " ".join([w for w in s.split() if w != ""])


_TRICKY = [
    "  Hello   World  ",
    "tab\tseparated\t\ttext",
    "well-- known",
    "a - b and c- d",
    "it 's  Don 't",
    "Why? Because, well.",
    "UPPER Case>Text",
    "end~ start~",
    "#hashtag # alone",
    "mixed>~#  - -- ' stuff.",
    "",
]


@pytest.mark.parametrize("text", _TRICKY)
def test_text_cleanup_matches_the_original_scorers(text):
    from acorn.lm.normalize import normalize_nlp, normalize_speech

    assert normalize_speech(text) == _speech_reference(text)
    assert normalize_nlp(text) == _nlp_reference(text)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Hello  World", "hello world"),
        ("a - b", "a b"),
        ("well--known", "wellknown"),
        ("it 's", "it's"),
        ("Why? Yes, so.", "why? yes, so."),
    ],
)
def test_normalize_speech_examples(text, want):
    from acorn.lm.normalize import normalize_speech

    assert normalize_speech(text) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("she>was~", "she was."),
        ("a  b\tc", "a b c"),
        ("#tag", "tag"),
        ("Kept Case>", "Kept Case"),
    ],
)
def test_normalize_nlp_examples(text, want):
    from acorn.lm.normalize import normalize_nlp

    assert normalize_nlp(text) == want
