"""acorn.viz: every plot returns a Figure from tiny synthetic inputs (Agg backend)."""

from __future__ import annotations

import re

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from acorn import viz  # noqa: E402
from acorn.eval.summary import SentenceErrors  # noqa: E402
from acorn.viz import palette  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _metrics(seen: float, unseen: dict[int, float]) -> dict:
    row = {
        "r2_train": seen + 0.05,
        "r2_seen_test": seen,
        "r2_unseen": unseen,
        "r2_mean_unseen": float(np.mean(list(unseen.values()))),
        "r2_all_days": seen,
    }
    return {
        "mode": "multi",
        "per_dataset": {"iw_j": row, "co_m": dict(row, r2_seen_test=seen - 0.1)},
    }


ACORN_METRICS = _metrics(0.7, {1: 0.6, 2: 0.55, 3: 0.5})
CEBRA_METRICS = _metrics(0.68, {1: 0.4, 2: 0.2, 3: 0.1})


def _title(ax) -> str:
    return ax.get_title("left") or ax.get_title()


def _bars(ax):
    return list(ax.patches)


def test_color_for_maps_paper_names_case_insensitively():
    assert palette.color_for("ACORN") == palette.ACORN == "#FF55BB"
    assert palette.color_for("acorn") == palette.color_for("ACORN")
    assert palette.color_for("ACORN-Multi") == palette.ACORN_MULTI
    assert palette.color_for("acorn multi") == palette.ACORN_MULTI
    assert palette.color_for("cebra") == palette.CEBRA
    assert palette.color_for("Cebra", paper=True) == palette.PAPER_FILLS["CEBRA"]
    assert palette.color_for("GRU-ADV") == palette.PAPER_FILLS["GRU-ADV"]
    grey = palette.color_for("something-new")
    assert grey in palette.GREYS
    assert palette.color_for("Something New") == palette.color_for("something-new")
    assert palette.UNSEEN_HATCH == "////"


def test_plot_r2_by_day_hatches_unseen_only():
    fig = viz.plot_r2_by_day({"ACORN": ACORN_METRICS, "CEBRA": CEBRA_METRICS}, "iw_j")
    assert isinstance(fig, Figure)
    bars = _bars(fig.axes[0])
    assert len(bars) == 2 * (1 + 3)
    hatches = [b.get_hatch() for b in bars]
    seen = [h for b, h in zip(bars, hatches, strict=True) if b.get_x() + b.get_width() / 2 < 0.7]
    assert all(not h for h in seen)
    assert sum(1 for h in hatches if h == "////") == 6
    assert _title(fig.axes[0]) and fig.axes[0].get_xlabel() and fig.axes[0].get_ylabel()
    assert fig.axes[0].get_legend() is not None


def test_plot_r2_by_day_single_result_and_ax():
    fig, ax = plt.subplots()
    out = viz.plot_r2_by_day(ACORN_METRICS, "IW-J", ax=ax)
    assert out is fig


def test_plot_r2_by_day_include_seen_false_draws_unseen_days_only():
    fig = viz.plot_r2_by_day(
        {"ACORN": ACORN_METRICS, "CEBRA": CEBRA_METRICS}, "iw_j", include_seen=False
    )
    ax = fig.axes[0]
    bars = sorted(_bars(ax), key=lambda b: b.get_x())
    assert len(bars) == 2 * 3
    assert all(b.get_hatch() == "////" for b in bars)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2", "3", "4"]
    # Unseen days in recording order, ACORN then CEBRA within each day.
    heights = [round(b.get_height(), 2) for b in bars]
    assert heights == [0.6, 0.4, 0.55, 0.2, 0.5, 0.1]
    # No seen-day divider, no mean line.
    assert not [ln for ln in ax.lines if len(set(ln.get_xdata())) == 1 and len(ln.get_xdata()) == 2]
    assert not any("seen day" in t.get_text() and "unseen" not in t.get_text() for t in ax.texts)
    texts = [t.get_text().lower() for t in ax.texts]
    assert not any("mean" in t for t in texts)
    assert "no unseen days" not in texts
    assert _title(ax).endswith("R² on unseen days")
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Unseen days" in legend and "Seen-day test" not in legend


def test_plot_r2_by_day_default_keeps_seen_day_and_draws_no_mean():
    ax = viz.plot_r2_by_day(ACORN_METRICS, "iw_j").axes[0]
    assert len(_bars(ax)) == 1 + 3
    assert [t.get_text() for t in ax.get_xticklabels()] == ["1", "2", "3", "4"]
    assert not any("mean" in t.get_text().lower() for t in ax.texts)
    assert (
        viz.plot_r2_by_day(ACORN_METRICS, "iw_j", include_seen=True).axes[0].get_xlim()
        == ax.get_xlim()
    )


def test_plot_seen_unseen_summary():
    fig = viz.plot_seen_unseen_summary({"ACORN": ACORN_METRICS, "CEBRA": CEBRA_METRICS})
    bars = _bars(fig.axes[0])
    assert len(bars) == 2 * 2 * 2  # datasets x methods x (seen, unseen)
    assert sum(1 for b in bars if b.get_hatch() == "////") == 4
    assert sum(1 for b in bars if not b.get_hatch()) == 4
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert labels == ["IW-J", "CO-M"]


def test_plot_robustness_has_no_hatching_and_labels_values():
    scores = {
        "ACORN": {"clean": 0.7, "gaussian": 0.6, "pgd": 0.5, "sigma": 0.75, "eps": 0.5},
        "CEBRA": {"clean": 0.7, "gaussian": 0.3, "pgd": 0.0, "sigma": 0.75, "eps": 0.5},
    }
    fig = viz.plot_robustness(scores)
    ax = fig.axes[0]
    assert all(not b.get_hatch() for b in _bars(ax))
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert "σ = 0.75" in ticks[1] and "ε = 0.5" in ticks[2]


def _day(rng, n_trials=4, length=60, n_labels=3, showcase=(1, 5)):
    actual = [rng.normal(size=(length, n_labels)) for _ in range(n_trials)]
    pred = [a + 0.3 * rng.normal(size=a.shape) for a in actual]
    return {
        "actual_trials": np.array(actual, dtype=object),
        "pred_trials": np.array(pred, dtype=object),
        "r2_overall": np.float32(0.5),
        "showcase_trial_idx": np.int32(showcase[0]),
        "showcase_start": np.int32(showcase[1]),
        "showcase_len": np.int32(40),
    }


def _payload(plot_type: str, key: str):
    rng = np.random.default_rng(0)
    manifest = {
        "dataset_key": key,
        "plot_type": plot_type,
        "seen_idx": 0,
        "unseen_idx": 3,
        "bin_size": 0.05,
        "pos_dims": [0, 1],
        "plot_channel_indices": [0, 2],
        "plot_channel_display": ["EDCr", "FCR"],
        "showcase_len": 40,
    }
    return {"manifest": manifest, "seen": _day(rng), "unseen": _day(rng)}


@pytest.mark.parametrize(
    ("plot_type", "key"), [("emg", "iw_j"), ("co_reach", "co_m"), ("rt_reach", "rt_m")]
)
def test_plot_traces(plot_type, key):
    from acorn.train.result import TrainResult

    result = TrainResult(model=None, plots={key: _payload(plot_type, key)})
    fig = viz.plot_traces(result, key)
    assert isinstance(fig, Figure)
    assert fig._suptitle is not None or any(_title(ax) for ax in fig.axes)


def test_plot_traces_multiple_methods():
    from acorn.train.result import TrainResult

    a = TrainResult(model=None, plots={"iw_j": _payload("emg", "iw_j")})
    b = TrainResult(model=None, plots={"iw_j": _payload("emg", "iw_j")})
    fig = viz.plot_traces({"ACORN": a, "CEBRA": b}, "iw_j")
    assert isinstance(fig, Figure)


def _emg_payload(noise=(0.1, 0.9, 0.5, 0.3, 0.7)):
    """EMG payload whose trial ``i`` has an error that grows with ``noise[i]``."""
    rng = np.random.default_rng(0)

    def day():
        actual = [np.sin(np.linspace(0, 6, 60))[:, None] * np.ones((1, 3)) for _ in noise]
        pred = [a + s * rng.normal(size=a.shape) for a, s in zip(actual, noise, strict=True)]
        return {
            "actual_trials": np.array(actual, dtype=object),
            "pred_trials": np.array(pred, dtype=object),
            "r2_overall": np.float32(0.5),
            "showcase_trial_idx": np.int32(0),
            "showcase_start": np.int32(0),
            "showcase_len": np.int32(40),
        }

    manifest = {
        "dataset_key": "iw_j",
        "plot_type": "emg",
        "seen_idx": 0,
        "unseen_idx": 3,
        "bin_size": 0.05,
        "label_names": ["EMG_ECRb", "EMG_FCR", "EMG_EDCr"],
        "plot_channel_indices": [1],
        "plot_channel_display": ["FCR"],
        "showcase_len": 40,
    }
    return {"manifest": manifest, "seen": day(), "unseen": day()}


def test_plot_traces_median_trial_and_channels():
    from acorn.train.result import TrainResult

    payload = _emg_payload()
    result = TrainResult(model=None, plots={"iw_j": payload})
    fig = viz.plot_traces(result, "iw_j", trial="median", channels=["EDCr", "EMG_ECRb"])
    axes = fig.axes
    assert len(axes) == 4  # 2 muscles x (seen day, unseen day)
    assert axes[0].get_ylabel().startswith("EDCr") and axes[2].get_ylabel().startswith("ECRb")
    # The median-error trial of the five is trial index 2, drawn as the ground truth line.
    truth = payload["seen"]["actual_trials"][2][:40, 2].astype(float)
    assert np.allclose(axes[0].lines[0].get_ydata(), truth)
    assert "test trial 3 of 5" in axes[0].get_title() and "test trial 3 of 5" in axes[1].get_title()


def test_plot_traces_explicit_trial_and_unknown_channel():
    from acorn.train.result import TrainResult

    result = TrainResult(model=None, plots={"iw_j": _emg_payload()})
    fig = viz.plot_traces(result, "iw_j", trial=4)
    assert "test trial 5 of 5" in fig.axes[0].get_title()
    with pytest.raises(ValueError, match="unknown channel"):
        viz.plot_traces(result, "iw_j", channels=["nope"])


def _texts(fig):
    return [t.get_text() for t in fig.findobj(lambda o: hasattr(o, "get_text"))]


@pytest.mark.parametrize(
    ("plot_type", "key"), [("emg", "iw_j"), ("co_reach", "co_m"), ("rt_reach", "rt_m")]
)
def test_plot_traces_r2_notes_default_shows_r2(plot_type, key):
    from acorn.train.result import TrainResult

    result = TrainResult(model=None, plots={key: _payload(plot_type, key)})
    fig = viz.plot_traces(result, key)
    assert any("R²" in s for s in _texts(fig))


@pytest.mark.parametrize(
    ("plot_type", "key"), [("emg", "iw_j"), ("co_reach", "co_m"), ("rt_reach", "rt_m")]
)
def test_plot_traces_r2_notes_false_drops_every_r2_text(plot_type, key):
    from acorn.train.result import TrainResult

    result = TrainResult(model=None, plots={key: _payload(plot_type, key)})
    fig = viz.plot_traces(result, key, r2_notes=False)
    assert not any("R²" in s for s in _texts(fig))
    assert fig._suptitle is not None and fig._suptitle.get_text()


def test_plot_traces_without_payload_raises():
    from acorn.train.result import TrainResult

    with pytest.raises(ValueError, match="no trace payload"):
        viz.plot_traces(TrainResult(model=None, plots={}), "perich_co_c_1")


@pytest.mark.parametrize("dims", [2, 3])
def test_plot_embedding(dims):
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(300, 8))
    fig = viz.plot_embedding(emb, rng.uniform(size=300), dims=dims, label_name="position")
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2  # scatter axes + colour bar
    fig = viz.plot_embedding(emb, rng.integers(0, 3, size=300), dims=dims, label_name="direction")
    assert fig.axes[0].get_legend() is not None


def test_plot_error_by_sentence():
    rng = np.random.default_rng(0)
    rep = SentenceErrors(
        dataset_key="nlp21",
        task_key="nlp",
        metric="CER",
        error=list(rng.uniform(0, 0.5, size=60)),
        wer=None,
        references=None,
        decoded=None,
        n_seen=20,
    )
    fig = viz.plot_error_by_sentence({"ACORN": rep, "CEBRA": {"error": list(rng.uniform(size=60))}})
    ax = fig.axes[0]
    assert ax.get_xlabel() and ax.get_ylabel() and _title(ax)
    assert ax.get_legend() is not None
    assert not any(p.get_hatch() for p in ax.patches)


def test_plot_error_by_sentence_fills_several_axes_of_one_figure():
    # Every plotting call detaches the figure from pyplot; the next axes of the same figure
    # must still get their legend (a detached figure has a bare canvas).
    rng = np.random.default_rng(1)
    reports = {
        "ACORN-Multi": {"error": list(rng.uniform(0, 0.5, size=40)), "n_seen": 10},
        "CEBRA": {"error": list(rng.uniform(size=40)), "n_seen": 10},
    }
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax in axes.flat:
        out = viz.plot_error_by_sentence(reports, ax=ax, title="one dataset")
        assert out is fig
        assert ax.get_legend() is not None


def test_plot_training_curves_motor_and_sequence():
    motor = [
        {"phase": "encoder_step", "step": i, "losses": {"iw_j": 5 - i * 0.1}, "adv": 4.0}
        for i in range(30)
    ]
    assert isinstance(viz.plot_training_curves(motor, window=5), Figure)
    seq = [
        {
            "phase": "ctc_step",
            "step": i,
            "ctc": {"nlp21": 3.0 - i * 0.05},
            "infonce": {"nlp21": 5.0},
        }
        for i in range(30)
    ]
    fig = viz.plot_training_curves({"ACORN": seq, "CEBRA": seq}, window=5)
    assert len(fig.axes) == 2
    with pytest.raises(ValueError):
        viz.plot_training_curves([])


def test_predictions_html_marks_the_wrong_sentence():
    refs = ["the cat sat", "hello world"]
    hyps = ["the cot sat", "hello world"]
    html = viz.predictions_html(refs, hyps, n=2, order="first")
    assert "<table" in html
    assert html != viz.predictions_html(refs, refs, n=2, order="first")  # the error is marked
    out = viz.show_predictions(refs, hyps)
    assert out is None or isinstance(out, str)


def _error_rows(seen: float, unseen: float) -> dict:
    return {
        "nlp10": {"metric": "CER", "seen": seen, "unseen": unseen, "all": unseen},
        "nlp21": {"metric": "CER", "seen": seen, "unseen": unseen, "all": unseen},
        "speech24": {"metric": "PER", "seen": seen + 0.2, "unseen": unseen + 0.2, "all": unseen},
    }


def test_plot_error_summary_panels_per_metric_and_hatches_unseen_only():
    fig = viz.plot_error_summary(
        {"ACORN-Multi": _error_rows(0.05, 0.2), "CEBRA": _error_rows(0.1, 0.4)}
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2  # handwriting (CER) and speech (PER) panels
    handwriting, speech = fig.axes
    assert handwriting.get_title("left") == "Handwriting" and speech.get_title("left") == "Speech"
    assert handwriting.get_ylabel() and handwriting.get_xlabel()
    assert len(handwriting.patches) == 8 and len(speech.patches) == 4
    # per dataset and method one solid (seen-day test) and one hatched (unseen) bar
    for ax in fig.axes:
        hatched = [bool(p.get_hatch()) for p in ax.patches]
        assert sum(hatched) == len(hatched) // 2
    assert fig._suptitle is not None and "seen" in fig._suptitle.get_text()
    assert fig.legends  # method colours and the seen/unseen key


def test_plot_error_summary_single_ax_and_dataset_order():
    fig, ax = plt.subplots()
    out = viz.plot_error_summary(_error_rows(0.05, 0.2), ax=ax, dataset_keys=["speech24", "NLP10"])
    assert out is fig
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Speech24\n(PER)", "NLP10\n(CER)"]
    with pytest.raises(ValueError):
        viz.plot_error_summary({"ACORN": {}})


def test_plot_embedding_grid_continuous_shares_one_colour_bar():
    rng = np.random.default_rng(0)
    embeddings = {"ACORN": rng.normal(size=(200, 8)), "CEBRA": rng.normal(size=(200, 8))}
    fig = viz.plot_embedding_grid(
        embeddings,
        rng.uniform(size=200),
        label_name="Position (m)",
        title="Test set",
        subtitles={"ACORN": "R² = 0.8"},
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 3  # two 3-D panels and one shared colour bar
    assert [ax.get_title() for ax in fig.axes[:2]] == ["ACORN", "CEBRA"]
    assert fig.axes[0].get_title(loc="center") and fig.axes[2].get_ylabel() == "Position (m)"
    # method titles use the method colour
    assert fig.axes[0].title.get_color() == viz.ACORN
    assert fig.axes[1].title.get_color() == viz.CEBRA


def test_plot_embedding_grid_categories_per_panel_labels_and_rows():
    rng = np.random.default_rng(1)
    embeddings = {f"Rat {i}": rng.normal(size=(50 + 10 * i, 5)) for i in range(3)}
    labels = {k: rng.integers(0, 2, size=len(v)) for k, v in embeddings.items()}
    fig = viz.plot_embedding_grid(
        embeddings,
        labels,
        categories={0: "left", 1: "right"},
        label_name="Direction",
        ncols=2,
    )
    assert len(fig.axes) == 3  # three panels, legend instead of a colour bar
    assert fig.legends and [t.get_text() for t in fig.legends[0].get_texts()] == ["left", "right"]
    # unknown names keep the plain ink colour, not a method colour
    assert fig.axes[0].title.get_color() not in (viz.ACORN, viz.CEBRA)
    with pytest.raises(ValueError, match="must match"):
        viz.plot_embedding_grid({"A": rng.normal(size=(10, 4))}, np.zeros(9))
    with pytest.raises(ValueError, match="fewer than 3"):
        viz.plot_embedding_grid({"A": rng.normal(size=(10, 2))}, np.zeros(10))
    with pytest.raises(ValueError, match="empty"):
        viz.plot_embedding_grid({}, np.zeros(0))


def test_plot_decoded_over_time_rows_columns_and_prefix_alignment():
    rng = np.random.default_rng(0)
    truth = np.sin(np.linspace(0, 6, 400))
    clean = truth + 0.05 * rng.normal(size=400)
    noisy = truth[:300] + 0.5 * rng.normal(size=300)  # a windowed decoder may stop early
    fig = viz.plot_decoded_over_time(
        truth,
        {
            "ACORN": {"Clean": clean, "Noise": noisy},
            "CEBRA": {"Clean": clean, "Noise": noisy[:200]},
        },
        bin_size=0.025,
        seconds=5,
        ylabel="Position (m)",
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 4  # two methods x two conditions
    clean_r2 = float(fig.axes[0].texts[0].get_text().split("=")[1])
    noisy_r2 = float(fig.axes[1].texts[0].get_text().split("=")[1])
    assert clean_r2 > 0.95 > noisy_r2  # a near-perfect clean decode, a degraded noisy one
    assert fig.axes[0].get_ylabel() == "ACORN\nPosition (m)"
    assert fig.legends and len(fig.legends[0].get_texts()) == 3  # truth + two methods
    # Ground truth is neutral near-black (not a method colour); ticks are round numbers.
    assert fig.axes[0].lines[0].get_color() == palette.GROUND_TRUTH == palette.INK
    assert palette.GROUND_TRUTH != palette.CEBRA
    for ax in fig.axes:
        ticks = ax.get_yticks().tolist()
        assert all(abs(t * 10 - round(t * 10)) < 1e-9 for t in ticks), ticks
        assert 2 <= len(ticks) <= 5 and ticks == fig.axes[0].get_yticks().tolist()


def test_plot_decoded_over_time_single_condition_and_columns():
    truth = np.stack([np.linspace(0, 1, 50), np.zeros(50)], axis=1)
    fig = viz.plot_decoded_over_time(truth, {"ACORN": truth + 0.01}, dim=0)
    assert len(fig.axes) == 1
    # one trace per method: a wide panel, no column title, and "both" for two variables
    assert fig.get_size_inches()[0] > 9 and not fig.axes[0].get_title()
    assert any("both variables together" in t.get_text() for t in fig.texts)
    nested = viz.plot_decoded_over_time(truth, {"ACORN": {"Clean": truth + 0.01}}, dim=0)
    assert nested.get_size_inches()[0] < 5 and nested.axes[0].get_title() == "Clean"
    three = np.concatenate([truth, truth[:, :1]], axis=1)
    fig = viz.plot_decoded_over_time(three, {"ACORN": three + 0.01}, dim=0)
    assert any("all 3 variables together" in t.get_text() for t in fig.texts)
    with pytest.raises(ValueError, match="empty"):
        viz.plot_decoded_over_time(truth, {})


def test_plot_decoded_over_time_reports_the_r2_of_the_drawn_variable_and_of_all_variables():
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(1)
    truth = np.stack([np.sin(np.linspace(0, 6, 300)), rng.normal(size=300), np.ones(300)], axis=1)
    clean = truth + 0.1 * rng.normal(size=truth.shape)
    short = truth[:200] + 0.4 * rng.normal(size=(200, 3))  # decoded prefix only
    fig = viz.plot_decoded_over_time(
        truth, {"ACORN": {"Clean": clean, "Noise": short}}, dim=1, seconds=2, bin_size=0.025
    )
    for ax, pred in zip(fig.axes, (clean, short), strict=True):
        n = len(pred)
        drawn, everything = (
            float(re.findall(r"-?\d+\.\d+", t.get_text())[-1]) for t in ax.texts[:2]
        )
        # the drawn variable, over everything decoded ...
        assert drawn == pytest.approx(r2_score(truth[:n, 1], pred[:, 1]), abs=0.006)
        # ... and the uniform average over all variables (the value the bar charts show)
        assert everything == pytest.approx(r2_score(truth[:n], pred), abs=0.006)


def test_plot_robustness_by_dataset_tints_conditions_and_labels_ticks():
    scores = {
        "hippo_achilles": {"clean": 0.8, "gaussian": 0.5, "pgd": 0.2, "sigma": 0.75, "eps": 0.5},
        "hippo_buddy": {"clean": 0.7, "gaussian": 0.4, "pgd": -0.1, "sigma": 0.75, "eps": 0.5},
    }
    fig = viz.plot_robustness_by_dataset(scores, labels={"hippo_achilles": "Achilles"})
    ax = fig.axes[0]
    assert all(not b.get_hatch() for b in _bars(ax))  # hatching is reserved for unseen days
    assert len(_bars(ax)) == 6
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert ticks[0] == "Achilles" and ticks[1]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["Clean", "Gaussian noise, σ = 0.75", "PGD attack, ε = 0.5"]
    fills = {b.get_facecolor() for b in _bars(ax)}
    assert len(fills) == 3  # one tint per condition
    with pytest.raises(ValueError, match="empty"):
        viz.plot_robustness_by_dataset({})


def test_plot_trial_features_heatmap_and_validation():
    rng = np.random.default_rng(0)
    fig = viz.plot_trial_features(rng.normal(size=(120, 16)), label="you can see it")
    ax = fig.axes[0]
    assert len(ax.images) == 1 and ax.images[0].get_array().shape == (16, 120)
    assert ax.get_xlabel() and ax.get_ylabel() and _title(ax)
    assert any("120 time bins" in t.get_text() for t in ax.texts)
    fig, ax = plt.subplots()
    assert viz.plot_trial_features(rng.normal(size=(30, 4)), ax=ax, colorbar=False) is fig
    with pytest.raises(ValueError, match="time bins"):
        viz.plot_trial_features(np.zeros(5))


def test_plot_trial_features_scale_is_symmetric_clipped_and_not_method_coloured():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 8))
    x[5, 2] = 500.0  # one huge spike must not set the colour scale
    image = viz.plot_trial_features(x).axes[0].images[0]
    lo, hi = image.get_clim()
    assert lo == -hi and 0 < hi < 10  # symmetric around zero, clipped well below the spike
    assert image.get_interpolation() == "antialiased"  # long trials are resampled, not aliased
    assert image.get_cmap().name == "RdBu_r"  # blue below average, red above: no pink/green
    assert viz.plot_trial_features(np.zeros((20, 3))).axes[0].images[0].get_clim() == (-1.0, 1.0)


def test_plot_recordings_shows_neural_activity_and_behaviour_side_by_side():
    rng = np.random.default_rng(0)
    seen = (rng.poisson(2.0, size=(600, 12)), rng.random((600, 4)))
    later = (rng.poisson(1.0, size=(500, 12)), rng.random((500, 4)))
    fig = viz.plot_recordings(
        {"Seen day": seen, "Unseen day": later},
        seconds=10,
        channels=[0, 2],
        channel_names=["a", "b", "c", "d"],
        title="Two recordings",
    )
    heat = [ax for ax in fig.axes if ax.images]
    assert len(heat) == 2 and all(h.images[0].get_array().shape == (12, 200) for h in heat)
    assert [h.get_title("left") for h in heat] == ["Seen day", "Unseen day"]
    colour_limits = {h.images[0].get_clim() for h in heat}
    assert len(colour_limits) == 1  # one shared colour scale
    traces = [ax for ax in fig.axes if len(ax.lines) == 2]
    assert len(traces) == 2 and traces[0].get_xlabel() == "Time (s)" and traces[0].get_ylabel()
    assert [t.get_text() for t in traces[0].get_yticklabels()] == ["a", "c"]
    assert fig._suptitle.get_text() == "Two recordings"


def test_plot_recordings_gives_each_raster_its_own_full_height_neuron_axis():
    # Recordings with different numbers of neurons must not share one neuron axis: a 48-neuron
    # recording would fill under half of its panel next to a 120-neuron one. Each raster spans
    # exactly its own units (whatever the order of the columns) and has its own tick labels.
    rng = np.random.default_rng(0)

    def recording(n_units):
        return rng.poisson(1.0, size=(100, n_units)), rng.random((100, 2))

    for order in ((120, 48, 66), (66, 120, 48), (48, 66, 120)):
        fig = viz.plot_recordings(
            {f"rat {i}": recording(n) for i, n in enumerate(order)}, seconds=None
        )
        heat = [ax for ax in fig.axes if ax.images]
        assert [h.images[0].get_array().shape[0] for h in heat] == list(order)
        assert [h.get_ylim() for h in heat] == [(n + 0.5, 0.5) for n in order]
        for i, a in enumerate(heat):
            for b in heat[i + 1 :]:
                assert not a.get_shared_y_axes().joined(a, b)
        fig.canvas.draw()
        for h, n in zip(heat, order, strict=True):
            ticks = [t for t in h.get_yticks() if 0.5 <= t <= n + 0.5]
            assert ticks and all(float(t).is_integer() for t in ticks)
            assert any(t.get_text() for t in h.get_yticklabels())  # labelled on every panel
        # the behaviour traces stay on one axis
        traces = [ax for ax in fig.axes if len(ax.lines) == 2]
        assert traces[0].get_shared_y_axes().joined(traces[0], traces[1])


def test_plot_recordings_accepts_tensors_and_validates():
    import torch

    x, y = torch.rand(80, 5), torch.rand(80, 3)
    fig = viz.plot_recordings({"only": (x, y)}, seconds=None)
    assert fig.axes[0].images[0].get_array().shape == (5, 80)
    with pytest.raises(ValueError, match="empty"):
        viz.plot_recordings({})
    with pytest.raises(ValueError, match="time bins"):
        viz.plot_recordings({"bad": (np.zeros(5), np.zeros((5, 2)))})
    with pytest.raises(ValueError, match="do not fit"):
        viz.plot_recordings({"only": (x, y)}, channels=[7])


def test_plot_robustness_ignores_the_predictions_entry():
    scores = {
        "clean": 0.8,
        "gaussian": 0.7,
        "pgd": 0.5,
        "sigma": 0.75,
        "eps": 0.5,
        "predictions": {"y": np.zeros((4, 1)), "clean": np.zeros((4, 1))},
    }
    fig = viz.plot_robustness({"ACORN": scores})
    assert len(_bars(fig.axes[0])) == 3


def _robustness_scores(clean, gaussian, pgd):
    return {"clean": clean, "gaussian": gaussian, "pgd": pgd, "sigma": 0.75, "eps": 0.5}


def test_plot_robustness_clip_below_cuts_bars_and_adds_a_legend_entry():
    scores = {
        "ACORN": _robustness_scores(0.7, 0.6, 0.5),
        "CEBRA": _robustness_scores(0.7, 0.3, -5.0),
    }
    fig = viz.plot_robustness(scores, clip_below=-1.0)
    ax = fig.axes[0]
    assert min(b.get_height() for b in _bars(ax)) == -1.0  # the -5 bar is cut at the floor
    assert any("5.00" in t.get_text() for t in ax.texts)  # its label keeps the true value
    assert any("Clipped" in t.get_text() for t in ax.get_legend().get_texts())
    plain = viz.plot_robustness(scores).axes[0]
    assert min(b.get_height() for b in _bars(plain)) == -5.0  # default is unchanged
    assert not any("Clipped" in t.get_text() for t in plain.get_legend().get_texts())


def test_plot_robustness_grid_one_panel_per_dataset_with_one_shared_legend():
    scores = {
        "ACORN": {
            "perich_co_c_1": _robustness_scores(0.7, 0.6, 0.5),
            "perich_co_j_1": _robustness_scores(0.6, 0.5, 0.4),
            "perich_co_t_1": _robustness_scores(0.5, 0.5, 0.3),
        },
        "CEBRA": {
            "perich_co_c_1": _robustness_scores(0.7, 0.2, -3.0),
            "perich_co_j_1": _robustness_scores(0.6, 0.1, -0.5),
            "perich_co_t_1": _robustness_scores(0.5, 0.2, -0.2),
        },
    }
    fig = viz.plot_robustness_grid(scores, clip_below=-1.0, title="Perich sessions")
    panels = [ax for ax in fig.axes if ax.get_visible()]
    assert len(panels) == 3  # the fourth slot of the 2 x 2 grid is hidden
    assert [_title(ax) for ax in panels] == ["CO-C 1", "CO-J 1", "CO-T 1"]
    assert all(len(_bars(ax)) == 6 and ax.get_legend() is None for ax in panels)
    assert all(not b.get_hatch() for ax in panels for b in _bars(ax))
    assert len({ax.get_ylim() for ax in panels}) == 1  # shared y-axis
    legend = [t.get_text() for t in fig.legends[0].get_texts()]
    assert legend[:2] == ["ACORN", "CEBRA"] and "Clipped" in legend[2]
    ticks = [t.get_text() for t in panels[0].get_xticklabels()]
    assert "σ = 0.75" in ticks[1] and "ε = 0.5" in ticks[2]


def test_plot_robustness_grid_order_labels_conditions_and_errors():
    scores = {
        "ACORN": {"perich_co_c_1": _robustness_scores(0.7, 0.6, 0.5)},
        "CEBRA": {"perich_co_c_1": _robustness_scores(0.6, 0.2, 0.0)},
    }
    fig = viz.plot_robustness_grid(
        scores,
        dataset_keys=["CO-C 1"],
        conditions=("clean",),
        labels={"perich_co_c_1": "Monkey C"},
    )
    (ax,) = [a for a in fig.axes if a.get_visible()]
    assert _title(ax) == "Monkey C" and len(_bars(ax)) == 2
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Clean"]
    assert not any("Clipped" in t.get_text() for t in fig.legends[0].get_texts())
    with pytest.raises(ValueError, match="empty"):
        viz.plot_robustness_grid({})


def test_prediction_comparison_has_a_column_per_method_and_marks_errors():
    refs = ["the cat sat", "hello world", "a b c"]
    hyps = {
        "ACORN": ["the cat sat", "hello world", "a b c"],
        "CEBRA": ["the cot sat", "hello word", "a c"],
    }
    markup = viz.prediction_comparison_html(refs, hyps, n=3)
    assert markup.count("<table") == 1
    assert "ACORN" in markup and "CEBRA" in markup and "Target" in markup
    assert palette.color_for("CEBRA") in markup  # the method colour in the header
    assert markup.count("<tr>") == 4  # header plus three sentences
    assert "0.000" in markup and "0.091" in markup  # one error per method and sentence
    out = viz.show_prediction_comparison(refs, hyps)
    assert out is None or isinstance(out, str)


def test_prediction_comparison_sections_and_sentence_choice():
    refs = [f"sentence {i}" for i in range(10)]
    hyps = {"ACORN": list(refs), "CEBRA": list(refs)}
    split = viz.prediction_comparison_html(refs, hyps, n=2, n_seen=4)
    assert "Seen days" in split and "Unseen days" in split
    assert split.count("<table") == 2
    spread = viz.prediction_comparison_html(refs, hyps, n=3, order="spread")
    assert "sentence 0" in spread and "sentence 9" in spread and "sentence 4" in spread
    assert "sentence 1<" not in spread  # not just the first ones
    errors = {"ACORN": [0.0, 0.5, 0.2], "CEBRA": [0.1, 0.1, 0.1]}
    same = ["a", "b", "c"]
    worst = viz.prediction_comparison_html(
        same, {"ACORN": same, "CEBRA": same}, n=1, order="worst", errors=errors
    )
    assert ">b<" in worst and ">a<" not in worst  # ranked by the first method's errors


def test_prediction_comparison_rejects_mismatched_input():
    with pytest.raises(ValueError, match="same length"):
        viz.prediction_comparison_html(["a", "b"], {"ACORN": ["a"]})
    with pytest.raises(ValueError, match="at least one method"):
        viz.prediction_comparison_html(["a"], {})
    with pytest.raises(ValueError, match="one entry per method"):
        viz.prediction_comparison_html(["a"], {"ACORN": ["a"]}, errors={"CEBRA": [0.0]})


def test_prediction_comparison_token_mode_aligns_whole_tokens():
    markup = viz.prediction_comparison_html(
        ["HH AH L OW SIL"], {"ACORN": ["HH AA L SIL"]}, tokens=True, metric="PER"
    )
    assert ">AA<" in markup and "PER" in markup


def test_plot_training_curves_skip_leaves_out_the_first_steps():
    history = [
        {"phase": "ctc_step", "step": i, "ctc": {"nlp21": 50.0 if i < 5 else 1.0}, "infonce": {}}
        for i in range(30)
    ]
    full = viz.plot_training_curves(history, window=3)
    trimmed = viz.plot_training_curves(history, window=3, skip=5)
    assert min(full.axes[0].lines[0].get_xdata()) == 0
    assert min(trimmed.axes[0].lines[0].get_xdata()) == 5
    assert max(trimmed.axes[0].lines[0].get_ydata()) == 1.0  # the high start is gone


def _session_metrics(*r2: float) -> dict:
    """Metrics of a within-session run: one test R² per Perich session, no unseen days."""
    keys = ["perich_co_c_1", "perich_co_j_1", "perich_co_t_1", "perich_co_m_1"]
    rows = {
        key: {"r2_train": 0.99, "r2_seen_test": value, "r2_unseen": {}, "r2_mean_unseen": np.nan}
        for key, value in zip(keys, r2, strict=False)
    }
    return {"mode": "multi", "per_dataset": rows}


def test_plot_r2_by_session_one_solid_bar_per_method_and_session():
    results = {
        "ACORN-Multi": _session_metrics(0.76, 0.74, 0.79, 0.74),
        "CEBRA": _session_metrics(0.78, 0.72, 0.78, -2.0),
    }
    fig = viz.plot_r2_by_session(results, title="Perich", clip_below=-1.0)
    (ax,) = fig.axes
    assert [t.get_text() for t in ax.get_xticklabels()] == ["CO-C 1", "CO-J 1", "CO-T 1", "CO-M 1"]
    assert len(_bars(ax)) == 8 and all(not b.get_hatch() for b in _bars(ax))  # no unseen days
    assert _title(ax) == "Perich" and ax.get_xlabel() == "Session"
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[:2] == ["ACORN-Multi", "CEBRA"] and "Clipped" in legend[2]
    assert "Unseen days" not in legend and "Seen-day test" not in legend
    assert any("2.00" in t.get_text() for t in ax.texts)  # the cut bar keeps its true value


def test_plot_r2_by_session_picks_sessions_and_validates():
    results = {"ACORN-Multi": _session_metrics(0.76, 0.74, 0.79, 0.74)}
    fig = viz.plot_r2_by_session(results, dataset_keys=["CO-M 1", "perich_co_c_1"])
    (ax,) = fig.axes
    assert [t.get_text() for t in ax.get_xticklabels()] == ["CO-M 1", "CO-C 1"]
    assert len(_bars(ax)) == 2
    assert not any("Clipped" in t.get_text() for t in ax.get_legend().get_texts())
    with pytest.raises(ValueError, match="no per-dataset"):
        viz.plot_r2_by_session({"ACORN-Multi": {"mode": "multi", "per_dataset": {}}})


def _lm_table(*, methods=("ACORN", "CEBRA")):
    import pandas as pd

    stages = ["Pre-LM (decoder only)", "n-gram LM", "Post-LM (n-gram + neural LM)"]
    rows = []
    for m, scale in zip(methods, (1.0, 2.0), strict=False):
        for stage, factor in zip(stages, (1.0, 0.5, 0.4), strict=True):
            seen, unseen = 0.05 * factor * scale, 0.2 * factor * scale
            rows.append(
                {"Method": m, "Stage": stage, "Seen WER": seen * 2, "Unseen WER": unseen * 2}
                | {"All WER": 0.0, "Seen CER": seen, "Unseen CER": unseen, "All CER": 0.0}
            )
    return pd.DataFrame(rows)


def test_plot_lm_scores_one_panel_per_metric_with_a_hatched_bar_per_unseen_group():
    fig = viz.plot_lm_scores(_lm_table(), title="NLP21")
    assert isinstance(fig, Figure)
    cer, wer = fig.axes
    assert cer.get_title("left").startswith("Character") and wer.get_title("left").startswith(
        "Word"
    )
    # three stages x two methods x (seen, unseen)
    assert len(cer.patches) == len(wer.patches) == 12
    for ax in fig.axes:
        hatched = [bool(p.get_hatch()) for p in ax.patches]
        assert sum(hatched) == 6 and hatched[1::2] == [True] * 6  # solid seen, hatched unseen
        assert [t.get_text() for t in ax.get_xticklabels()][1] == "n-gram LM"
        assert ax.get_ylabel() and ax.get_xlabel()
    labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert labels == ["ACORN", "CEBRA", "Seen-day test", "Unseen days"]
    assert fig._suptitle.get_text() == "NLP21"


def test_plot_lm_scores_single_method_metric_choice_and_validation():
    table = _lm_table(methods=("ACORN",)).drop(columns="Method")  # a table of one run
    fig = viz.plot_lm_scores(table, metrics=("WER",))
    (ax,) = fig.axes
    assert len(ax.patches) == 6
    assert [t.get_text() for t in fig.legends[0].get_texts()][0] == "ACORN"
    with pytest.raises(ValueError, match="Unseen CER"):
        viz.plot_lm_scores(table.drop(columns="Unseen CER"))


def test_plot_error_summary_single_dataset_layout():
    rows = {"nlp21": _error_rows(0.033, 0.225)["nlp21"]}
    title = "NLP21: pre-LM error on the seen-day test set and on unseen days"
    fig = viz.plot_error_summary({"ACORN": rows, "CEBRA": rows}, title=title)
    four = viz.plot_error_summary({"ACORN": _error_rows(0.05, 0.2)})
    # One group: a narrow figure, not the width of the multi-dataset case.
    assert fig.get_figwidth() < 5.5 < four.get_figwidth()
    renderer = FigureCanvasAgg(fig).get_renderer()
    suptitle = fig._suptitle.get_window_extent(renderer)
    assert suptitle.x1 < fig.bbox.x1 - 0.2 * fig.dpi  # title fully inside, with a margin
    legend = fig.legends[0].get_window_extent(renderer)
    ax_box = fig.axes[0].get_window_extent(renderer)
    assert abs((legend.x0 + legend.x1) / 2 - (ax_box.x0 + ax_box.x1) / 2) < 0.1 * fig.dpi
    x0, x1 = fig.axes[0].get_xlim()
    assert x1 - x0 < 1.5  # the group fills the axes


def test_plot_r2_by_session_labels():
    result = {"per_dataset": {"co_m": {"r2_seen_test": 0.6}, "iw_j": {"r2_seen_test": 0.4}}}
    keys = ["co_m", "iw_j"]

    def ticks(**kw):
        fig = viz.plot_r2_by_session(result, dataset_keys=keys, **kw)
        return [t.get_text() for t in fig.axes[0].get_xticklabels()]

    default = ticks()
    assert ticks(labels={"co_m": "Monkey M"}) == ["Monkey M", default[1]]
    assert ticks(labels=["A", "B"]) == ["A", "B"]
    with pytest.raises(ValueError):
        ticks(labels=["only one"])
