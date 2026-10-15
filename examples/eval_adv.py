"""Score a trained model under an adversarial PGD attack (10 steps, l2 budget epsilon).

Evaluation helper: it does not train, and running the file only prints this help.
After ``train_model``, call ``score_result_adv(result, x_by_key, y_by_key, epsilon=0.5)`` with a
``TrainResult``. Paper robustness test: epsilon = 0.5 (Fig. 5, Fig. 10, Table 16).

Usage: python examples/eval_adv.py --help

# HYPERS none (evaluation helper, does not train); 10-step attack
"""

from __future__ import annotations

from acorn import TrainResult
from acorn.eval.adv import l2_attack_eval


def score_result_adv(
    result: TrainResult, x_by_key: dict, y_by_key: dict, epsilon: float = 0.5
) -> dict:
    decoder0 = next(iter(result.decoders.values()))
    device = next(decoder0.parameters()).device
    out = {}
    for key, decoder in result.decoders.items():
        x = x_by_key[key].to(device)
        y = y_by_key[key].to(device)
        x_adv = l2_attack_eval(x, y, result.model, decoder, key, epsilon=epsilon, device=device)
        emb = result.model.transform(x_adv, key)
        out[key] = float(decoder.score(emb, y, device))
    return out


def main(argv: list[str] | None = None) -> None:
    # Imported lazily: the scoring function above must stay importable without the sibling
    # ``_common`` module on ``sys.path``.
    from _common import help_parser

    parser = help_parser(__doc__)
    parser.parse_args(argv)
    parser.print_help()


if __name__ == "__main__":
    main()
