"""Run the mgd14 recipe through the Python interface.

This is the intended path for composing a full recipe in code: pick the
registered name, set the matching hyperparameters, call ``train_model``.
The CLI (``run.py --recipe ...``) is a thinner demo that only switches the
registered decoder + encoder trainer; this script sets the rest of the
mgd14 hyperparameters as well.

Requires CUDA. Example::

    python examples/mgd14_recipe.py
"""

from __future__ import annotations

from acorn import AdvConfig, TrainConfig, train_model

RECIPE = "offset36_gru_advdec"


def main() -> None:
    cfg = TrainConfig(
        dataset_keys=["jango"],
        output_dir="runs/mgd14_demo",
        recipe=RECIPE,
        enc_lr=0.02,
        batch_size=1024,
        adv=AdvConfig(enabled=True, eps=0.5, style="bin"),
    )
    train_model(cfg)


if __name__ == "__main__":
    main()
