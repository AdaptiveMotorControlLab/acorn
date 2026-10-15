"""``original_preset`` maps each decoding task to the paper's language-model settings."""

from __future__ import annotations

import math

import pytest

from acorn.lm.presets import original_preset


def test_original_preset_nlp():
    preset = original_preset("nlp")
    assert preset.graph_tier == "nlp_3gram"
    assert preset.search_acoustic_scale == 0.8
    assert preset.nbest == 10
    assert preset.beam == 17.0
    assert preset.blank_penalty == pytest.approx(math.log(11.0))
    assert preset.mix_acoustic_scale == 0.5
    assert preset.neural_alpha == 1.0
    assert preset.neural_model == "gpt2-xl"
    assert preset.neural_8bit is False
    assert preset.lattice_rescore is False


def test_original_preset_speech():
    preset = original_preset("speech")
    assert preset.graph_tier == "speech_5gram"
    assert preset.search_acoustic_scale == 0.5
    assert preset.nbest == 100
    assert preset.beam == 18.0
    assert preset.blank_penalty == pytest.approx(math.log(7.0))
    assert preset.lattice_rescore is True
    assert preset.neural_alpha == 0.5
    assert preset.neural_model == "facebook/opt-6.7b"
    assert preset.neural_8bit is True
    assert preset.mix_acoustic_scale == 0.5
