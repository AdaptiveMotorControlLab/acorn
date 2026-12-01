"""Plotting for ACORN results: paper palette, seen/unseen bars, traces, embeddings, language.

Needs matplotlib (``pip install "acorn[plot]"``). It is imported lazily, only when a
plotting function runs, so ``import acorn`` and ``import acorn.viz`` work without it.
Every plotting function returns the matplotlib ``Figure``, already detached from pyplot.
In a notebook, a plotting call on the last line of a cell shows the figure once. If you
assign it (``fig = ...``) or make several plots in one cell, show each with
``display(fig)``. In a script, save it with ``fig.savefig(...)``.

Examples
--------
>>> from acorn import viz
>>> fig = viz.plot_seen_unseen_summary({"ACORN": result, "CEBRA": baseline})  # doctest: +SKIP
"""

from acorn.viz.bars import (
    plot_error_summary,
    plot_r2_by_day,
    plot_r2_by_day_grid,
    plot_r2_by_session,
    plot_robustness,
    plot_robustness_grid,
    plot_seen_unseen_summary,
)
from acorn.viz.by_dataset import plot_robustness_by_dataset
from acorn.viz.curves import plot_error_by_sentence, plot_training_curves
from acorn.viz.decoded import plot_decoded_over_time
from acorn.viz.embedding import plot_embedding, plot_embedding_grid
from acorn.viz.language import plot_lm_scores
from acorn.viz.live import LiveDecoding
from acorn.viz.palette import (
    ACORN,
    ACORN_MULTI,
    CEBRA,
    GROUND_TRUTH,
    METHOD_COLORS,
    PAPER_FILLS,
    UNSEEN_HATCH,
    color_for,
    display_name,
    style_context,
    use_style,
)
from acorn.viz.recordings import plot_recordings
from acorn.viz.text import (
    prediction_comparison_html,
    predictions_html,
    show_prediction_comparison,
    show_predictions,
)
from acorn.viz.traces import plot_traces
from acorn.viz.trials import plot_trial_features

__all__ = [
    "ACORN",
    "ACORN_MULTI",
    "CEBRA",
    "GROUND_TRUTH",
    "METHOD_COLORS",
    "PAPER_FILLS",
    "UNSEEN_HATCH",
    "LiveDecoding",
    "color_for",
    "display_name",
    "plot_decoded_over_time",
    "plot_embedding",
    "plot_embedding_grid",
    "plot_error_by_sentence",
    "plot_error_summary",
    "plot_lm_scores",
    "plot_r2_by_day",
    "plot_r2_by_day_grid",
    "plot_r2_by_session",
    "plot_recordings",
    "plot_robustness",
    "plot_robustness_by_dataset",
    "plot_robustness_grid",
    "plot_seen_unseen_summary",
    "plot_traces",
    "plot_trial_features",
    "plot_training_curves",
    "prediction_comparison_html",
    "predictions_html",
    "show_prediction_comparison",
    "show_predictions",
    "style_context",
    "use_style",
]
