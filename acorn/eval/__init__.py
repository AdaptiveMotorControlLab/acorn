"""Evaluation: windowed R^2, decoder probes, plot export."""

from acorn.eval.decoder_probe import evaluate_embedding_decoders, train_session_decoder
from acorn.eval.windowed import collect_stream_trial_predictions, evaluate_r2
from acorn.utils.amp import amp_ctx

__all__ = [
    "amp_ctx",
    "collect_stream_trial_predictions",
    "evaluate_embedding_decoders",
    "evaluate_r2",
    "train_session_decoder",
]
