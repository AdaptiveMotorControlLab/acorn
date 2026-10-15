"""Evaluation: windowed R^2, decoder probes, plot export."""

from acorn.eval.adv import l2_attack_eval
from acorn.eval.consistency import session_consistency_score
from acorn.eval.decoder_probe import evaluate_embedding_decoders, train_session_decoder
from acorn.eval.lm_scores import LM_STAGES, lm_scores
from acorn.eval.noise import score_under_gaussian_noise
from acorn.eval.robustness import evaluate_robustness, load_eval_data
from acorn.eval.sequence.export import export_logits
from acorn.eval.summary import (
    SentenceErrors,
    seen_sentence_count,
    seen_unseen_errors,
    sentence_errors,
    summary_table,
)
from acorn.eval.windowed import collect_stream_trial_predictions, evaluate_r2
from acorn.utils.amp import amp_ctx

__all__ = [
    "LM_STAGES",
    "SentenceErrors",
    "amp_ctx",
    "collect_stream_trial_predictions",
    "evaluate_embedding_decoders",
    "evaluate_r2",
    "evaluate_robustness",
    "export_logits",
    "l2_attack_eval",
    "lm_scores",
    "load_eval_data",
    "score_under_gaussian_noise",
    "seen_sentence_count",
    "seen_unseen_errors",
    "sentence_errors",
    "session_consistency_score",
    "summary_table",
    "train_session_decoder",
]
