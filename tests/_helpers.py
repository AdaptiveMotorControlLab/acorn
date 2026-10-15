"""Helpers shared by several test modules (import from ``tests._helpers``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from acorn.data.sequence.collate import SequenceSession, SequenceSplit
from acorn.lm.nbest import Hypothesis, NBest, save_nbest
from acorn.models.encoder import AcornEncoder
from acorn.train.config import AdvConfig
from acorn.train.sequence.config import SequenceTrainConfig

NLP_VOCAB = ["<BLANK>", ">", ",", "?", "~", "'"] + [chr(ord("a") + i) for i in range(26)]


def copy_dropoutv2_into_multi(v2, multi, session_key: str) -> None:
    sk = AcornEncoder._safe_key(session_key)
    v2_sd = v2.state_dict()
    mapped = {}
    for key, value in v2_sd.items():
        if not key.startswith("net."):
            continue
        parts = key.split(".")
        idx = int(parts[1])
        rest = ".".join(parts[2:])
        if idx == 0:
            mapped[f"session_layer.session_dict.{sk}.{rest}"] = value
        elif 1 <= idx <= 18:
            mapped[f"first_net.{idx - 1}.{rest}"] = value
        elif idx == 19:
            mapped[f"last_layer_multi.session_dict.{sk}.{rest}"] = value
        else:
            mapped[f"last_net.{idx - 20}.{rest}"] = value
    missing = multi.load_state_dict(mapped, strict=False)
    unexpected = [k for k in missing.unexpected_keys if not k.startswith("smoothers.")]
    assert not unexpected, unexpected


def write_export(
    root: Path,
    session_keys: tuple[str, ...] = ("nlp21",),
    *,
    logits=None,
    label_ids=None,
    transcripts: list[str] | None = ("she was.",),
) -> Path:
    """Write a CTC export directory (one ``<key>_logits.pt`` per session plus its manifest)."""
    logits = [torch.zeros(2, 32)] if logits is None else logits
    label_ids = [torch.tensor([1])] if label_ids is None else label_ids
    root.mkdir(parents=True, exist_ok=True)
    datasets = []
    for key in session_keys:
        dest = root / f"{key}_logits.pt"
        bundle = {
            "logits": logits,
            "input_lengths": torch.tensor([t.shape[0] for t in logits], dtype=torch.long),
            "label_ids": label_ids,
            "dataset_key": key,
            "task_key": "nlp",
            "session_key": key,
            "vocab": NLP_VOCAB,
            "blank_index": 0,
        }
        if transcripts is not None:
            bundle["transcripts"] = list(transcripts)
        torch.save(bundle, dest)
        datasets.append(
            {
                "dataset_key": key,
                "task_key": "nlp",
                "session_key": key,
                "vocab": NLP_VOCAB,
                "blank_index": 0,
                "path": dest.name,
                "has_transcripts": transcripts is not None,
            }
        )
    manifest = {"schema": "acorn.ctc_export.v1.1", "datasets": datasets}
    (root / "ctc_export_manifest.json").write_text(json.dumps(manifest, indent=2))
    return root


def patch_runtime_success(monkeypatch, tmp_path, job_dirs):
    """Mock Docker, the LM graphs and both containers so ``rescore_export`` runs end to end."""
    cache = tmp_path / "graphs"
    cache.mkdir()
    (cache / "TLG.fst").write_bytes(b"fst")
    (cache / "words.txt").write_text("<eps>\n>\n,\n?\n.\n'\n")

    monkeypatch.setattr("acorn.lm.docker_run.shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr("acorn.lm.docker_run._docker_info_text", lambda fmt: "")
    monkeypatch.setattr("acorn.lm.docker_run.docker_has_nvidia_runtime", lambda: True)
    monkeypatch.setattr("acorn.lm.docker_run.docker_image_exists", lambda image: True)
    monkeypatch.setattr("acorn.lm.runtime.ensure_images", lambda **k: None)
    monkeypatch.setattr("acorn.lm.runtime.require_ram", lambda *a, **k: None)
    monkeypatch.setattr("acorn.lm.runtime.ensure_graphs", lambda *a, **k: cache)
    monkeypatch.setattr("acorn.lm.runtime.require_tlg_dir", lambda *a, **k: None)

    def fake_kaldi(job_dir, tlg_dir, out_path, preset, **kwargs):
        job_dirs.append(Path(job_dir))
        nbest = NBest(
            session_key="nlp21",
            task_key="nlp",
            trials=[[Hypothesis(text="she was.", acoustic_score=0.0, ngram_score=0.0)]],
        )
        save_nbest(nbest, out_path)

    def fake_neural(nbest_path, out_path, preset, **kwargs):
        Path(out_path).write_text(
            json.dumps({"schema": "acorn_lm.rescored.v1", "decoded": ["she was."]})
        )

    monkeypatch.setattr("acorn.lm.runtime.run_kaldi_decode", fake_kaldi)
    monkeypatch.setattr("acorn.lm.runtime.run_neural_rescore", fake_neural)


def smooth_latent_recording(n_bins: int = 600, n_neurons: int = 16, seed: int = 0):
    """Neurons that mix a slow 2-D rotation plus noise: time-contrastive structure to learn."""
    generator = torch.Generator().manual_seed(seed)
    t = torch.arange(n_bins, dtype=torch.float32)
    latent = torch.stack([torch.sin(t / 40), torch.cos(t / 40)], dim=1)
    mixing = torch.randn(2, n_neurons, generator=generator)
    spikes = latent @ mixing + 0.1 * torch.randn(n_bins, n_neurons, generator=generator)
    return spikes, latent


def memorizable_session(n_trials: int = 3, n_frames: int = 48, n_features: int = 6):
    """A tiny sequence session whose train, validation and test splits are the same trials."""
    rng = np.random.default_rng(0)
    num_classes = 5
    split = SequenceSplit(
        features=[
            rng.standard_normal((n_frames, n_features)).astype(np.float32) for _ in range(n_trials)
        ],
        labels=[rng.integers(1, num_classes, size=4, dtype=np.int64) for _ in range(n_trials)],
    )
    return SequenceSession(
        session_key="nlp21",
        task_key="nlp",
        use_smooth=False,
        n_features=n_features,
        num_classes=num_classes,
        vocab=tuple(str(i) for i in range(num_classes)),
        blank_index=0,
        train=split,
        validation=split,
        test=split,
    )


def tiny_sequence_config(**overrides) -> SequenceTrainConfig:
    """A CPU sequence config small enough to train in well under a second per step."""
    settings = {
        "dataset_keys": ["nlp21"],
        "batch_size": 3,
        "kernel": 4,
        "stride": 2,
        "hidden": 8,
        "layers": 1,
        "dropout": 0.0,
        "hidden_dim": 16,
        "embedding_dim": 8,
        "offset": 2,
        "cont_batch": 8,
        "validation_every": 1000,
        "enc_lr": 0.02,
        "lr_end": 0.02,
        "adv": AdvConfig(enabled=False),
        "device": "cpu",
    }
    return SequenceTrainConfig(**{**settings, **overrides})
