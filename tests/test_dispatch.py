"""``train_model`` routes a config to its family runner; recipes are resolved through the registry."""

from __future__ import annotations

import numpy as np

from acorn.runners.dispatch import train_model
from acorn.train.config import AdvConfig, TrainConfig
from acorn.train.sequence.config import SequenceTrainConfig


def test_dispatch_routes_by_config_class():
    orig_tba = train_model.registry[TrainConfig]
    orig_seq = train_model.registry[SequenceTrainConfig]
    orig_dict = train_model.registry[dict]
    train_model.register(TrainConfig, lambda cfg: {"family": "tba"})
    train_model.register(dict, lambda cfg: {"family": "tba"})
    train_model.register(SequenceTrainConfig, lambda cfg: {"family": "seq"})
    try:
        tba = TrainConfig(dataset_keys=["iw_j"])
        seq = SequenceTrainConfig(dataset_keys=["nlp21"])
        assert train_model(tba) == {"family": "tba"}
        assert train_model(seq) == {"family": "seq"}
        assert train_model({"dataset_keys": ["iw_j"]})["family"] == "tba"
    finally:
        train_model.register(TrainConfig, orig_tba)
        train_model.register(dict, orig_dict)
        train_model.register(SequenceTrainConfig, orig_seq)


def test_sequence_runner_consults_get_sequence_recipe(tmp_path, monkeypatch):
    from acorn.data.sequence.collate import SequenceSession, SequenceSplit
    from acorn.models.registry import (
        DEFAULT_SEQUENCE_RECIPE,
        SEQUENCE_RECIPE_REGISTRY,
        SequenceRecipeSpec,
        get_sequence_recipe,
        register_sequence_recipe,
    )
    from acorn.models.sequence.multi_task_model import SequenceMultiTaskModel
    from acorn.runners.sequence import train_sequence_model
    from acorn.train.sequence.ctc_trainer import CtcTrainer

    dummy_name = "offset36_ctc_test_dummy"
    register_sequence_recipe(
        SequenceRecipeSpec(
            name=dummy_name,
            display_name="test dummy CTC",
            multi_cls=SequenceMultiTaskModel,
            trainer_cls=CtcTrainer,
        )
    )
    called: list[str] = []
    real = get_sequence_recipe

    def spy(name: str = DEFAULT_SEQUENCE_RECIPE):
        called.append(name)
        return real(name)

    monkeypatch.setattr("acorn.runners.sequence.get_sequence_recipe", spy)

    rng = np.random.default_rng(0)
    f, t, n_cls = 6, 48, 5
    split = SequenceSplit(
        features=[rng.standard_normal((t, f)).astype(np.float32) for _ in range(3)],
        labels=[rng.integers(1, n_cls, size=4, dtype=np.int64) for _ in range(3)],
    )
    session = SequenceSession(
        session_key="nlp21",
        task_key="nlp",
        use_smooth=False,
        n_features=f,
        num_classes=n_cls,
        vocab=tuple(str(i) for i in range(n_cls)),
        blank_index=0,
        train=split,
        validation=split,
        test=split,
    )
    monkeypatch.setattr("acorn.runners.sequence.load_sequence_session", lambda *a, **k: session)
    try:
        cfg = SequenceTrainConfig(
            dataset_keys=["nlp21"],
            recipe=dummy_name,
            n_batch=1,
            batch_size=2,
            kernel=4,
            stride=2,
            hidden=8,
            layers=1,
            dropout=0.0,
            hidden_dim=16,
            embedding_dim=8,
            offset=2,
            cont_batch=8,
            validation_every=10,
            adv=AdvConfig(enabled=False),
            device="cpu",
        )
        result = train_sequence_model(cfg)
        assert called == [dummy_name]
        assert result.metrics["recipe"] == dummy_name
    finally:
        SEQUENCE_RECIPE_REGISTRY.pop(dummy_name, None)
