"""Tests of acorn.viz.LiveDecoding, its figure, the pushed bundles and the replay (Agg backend)."""

from __future__ import annotations

import base64
import io
import types

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from acorn import viz  # noqa: E402
from acorn.data.sequence.vocabs import NLP_VOCAB  # noqa: E402
from acorn.viz.live import LiveDecoding  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _live(labels=None, n_bins: int = 120):
    session = types.SimpleNamespace(vocab=NLP_VOCAB, blank_index=0)
    screen = LiveDecoding(session, labels, n_bins=n_bins, bin_s=0.02)
    bundles: list[dict[str, str]] = []
    screen._push = bundles.append
    return screen, bundles


def _received(n: int, features: int = 16) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((n, features)).astype(np.float32)


def _logits(*symbols: str) -> np.ndarray:
    """One model step per symbol. The named vocabulary entry wins, blank otherwise."""
    picks = np.array([NLP_VOCAB.index(symbol) for symbol in symbols])
    logits = np.zeros((len(symbols), 32), dtype=np.float32)
    logits[:, 0] = 1.0
    rows = np.arange(len(symbols))
    logits[rows, 0] = 0.0
    logits[rows, picks] = 1.0
    return logits


def _image(data: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data)))


def test_text_is_greedy_ctc_with_readable_symbols():
    labels = [NLP_VOCAB.index(s) for s in ("h", "i", ">", "o", "~")]
    screen, _ = _live(labels)
    logits = _logits("<BLANK>", "a", ">", "h", "i", "~", "<BLANK>", "<BLANK>")
    screen.update(_received(40), logits, 12.0)
    assert screen.text == "a hi."
    assert screen.prompt == "hi o."


def test_repeats_merge_but_not_across_a_blank():
    screen, _ = _live()
    screen.update(_received(40), _logits("h", "h", "<BLANK>", "h", "i", "i"), 12.0)
    assert screen.text == "hhi"


def test_accepts_torch_tensors_like_numpy():
    torch = pytest.importorskip("torch")
    received, logits = _received(40), _logits("<BLANK>", "a", ">", "h", "i", "~")
    numpy_screen, _ = _live()
    numpy_screen.update(received, logits, 12.0)
    torch_screen, _ = _live()
    torch_screen.update(torch.tensor(received), torch.tensor(logits), 12.0)
    assert numpy_screen.text == torch_screen.text == "a hi."


def test_each_update_records_latency_and_pushes_a_jpeg():
    screen, bundles = _live()
    for n, latency in ((40, 12.5), (80, 14.0), (120, 13.0)):
        screen.update(_received(n), _logits("<BLANK>"), latency)
    assert screen.latency_ms == [12.5, 14.0, 13.0]
    assert len(bundles) == 3
    for bundle in bundles:
        assert set(bundle) == {"image/jpeg"}
        assert _image(bundle["image/jpeg"]).size == (1100, 630)


def test_replay_pushes_an_animated_webp_with_a_jpeg_fallback():
    screen, bundles = _live()
    for n in (40, 80, 120):
        screen.update(_received(n), _logits("h", "i"), 12.0)
    # Frames half a second apart, so that every one of them is kept in the recording.
    screen._frames = [(0.5 * i, data) for i, (_, data) in enumerate(screen._frames)]

    assert screen.replay() is None
    bundle = bundles[-1]
    html = bundle["text/html"]
    assert "Replay of the live run" in html
    marker = "data:image/webp;base64,"
    assert marker in html
    movie = _image(html.split(marker, 1)[1].split('"', 1)[0])
    assert movie.format == "WEBP"
    assert movie.n_frames > 1
    assert movie.width == 880
    assert "image/jpeg" in bundle


def test_replay_before_any_update_raises():
    screen, bundles = _live()
    with pytest.raises(ValueError, match="update"):
        screen.replay()
    assert bundles == []


@pytest.mark.parametrize(("n_bins", "bin_s"), [(0, 0.02), (120, 0.0)])
def test_constructor_rejects_non_positive_stream_size(n_bins, bin_s):
    session = types.SimpleNamespace(vocab=NLP_VOCAB, blank_index=0)
    with pytest.raises(ValueError, match="positive"):
        LiveDecoding(session, n_bins=n_bins, bin_s=bin_s)


def test_live_decoding_is_exported():
    assert "LiveDecoding" in viz.__all__
    assert viz.LiveDecoding is LiveDecoding
