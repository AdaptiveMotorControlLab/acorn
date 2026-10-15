"""The language-model runtime raises on use, not on import, and never writes or builds first."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import torch

from acorn.data.sequence.collate import SequenceSession, SequenceSplit
from acorn.eval.sequence.export import export_all_sessions
from acorn.lm.errors import LmPrerequisiteError
from acorn.lm.hardware import require_ram
from acorn.lm.presets import original_preset
from acorn.lm.runtime import require_lm_runtime, rescore_export


class _DummyModel:
    def eval(self):
        return self

    def __call__(self, x, x_len, session_key):
        t = x.shape[1]
        return x.new_zeros(x.shape[0], t, 5), x_len


def _tiny_sessions():
    split = SequenceSplit(features=[np.zeros((2, 4), np.float32)], labels=[np.array([1])])
    session = SequenceSession(
        session_key="nlp10",
        task_key="nlp",
        use_smooth=False,
        n_features=4,
        num_classes=5,
        vocab=tuple(str(i) for i in range(5)),
        blank_index=0,
        train=split,
        validation=split,
        test=split,
    )
    return {"nlp10": session}


def _require_runtime(_export_dir):
    require_lm_runtime(["nlp"], assume_yes=True)


def _export_with_lm(_export_dir):
    export_all_sessions(
        _DummyModel(), _tiny_sessions(), torch.device("cpu"), use_lm=True, assume_yes=True
    )


def _rescore(export_dir):
    rescore_export(export_dir, assume_yes=True)


@pytest.mark.parametrize("call", [_require_runtime, _export_with_lm, _rescore])
def test_missing_docker_raises_on_use_and_writes_or_builds_nothing(monkeypatch, tmp_path, call):
    builds = []
    monkeypatch.setattr("acorn.lm.docker_run.shutil.which", lambda name: None)
    monkeypatch.setattr("acorn.lm.docker_run.build_kaldi_image", lambda **k: builds.append("k"))
    monkeypatch.setattr("acorn.lm.docker_run.build_neural_image", lambda **k: builds.append("n"))
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    (export_dir / "ctc_export_manifest.json").write_text("{}")
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    before = sorted(tmp_path.rglob("*"))
    with pytest.raises(LmPrerequisiteError, match="docker"):
        call(export_dir)
    assert builds == []
    assert sorted(tmp_path.rglob("*")) == before  # no logits, metrics or job files


def test_speech_without_nvidia_raises_before_gpus(monkeypatch):
    monkeypatch.setattr("acorn.lm.docker_run.shutil.which", lambda name: "/usr/bin/docker")
    monkeypatch.setattr("acorn.lm.docker_run._docker_info_text", lambda fmt: "")
    monkeypatch.setattr("acorn.lm.runtime.docker_has_nvidia_runtime", lambda: False)
    ram_calls = []
    monkeypatch.setattr(
        "acorn.lm.runtime.require_ram",
        lambda *a, **k: ram_calls.append(True),
    )
    builds = []
    monkeypatch.setattr("acorn.lm.runtime.ensure_images", lambda **k: builds.append("img"))
    with pytest.raises(LmPrerequisiteError, match="NVIDIA"):
        require_lm_runtime(["speech"], assume_yes=True, host_ram_bytes=400 * 1024**3)
    assert builds == []


@pytest.mark.parametrize(("tasks", "host_gib"), [(["speech"], 400), (["nlp"], 72)])
def test_dead_daemon_raises_a_daemon_error_before_any_build(monkeypatch, tasks, host_gib):
    monkeypatch.setattr("acorn.lm.docker_run.shutil.which", lambda name: "/usr/bin/docker")
    builds = []
    monkeypatch.setattr("acorn.lm.docker_run.build_kaldi_image", lambda **k: builds.append("k"))
    monkeypatch.setattr("acorn.lm.docker_run.build_neural_image", lambda **k: builds.append("n"))

    def boom(cmd, *args, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr("acorn.lm.docker_run.subprocess.run", boom)
    with pytest.raises(LmPrerequisiteError, match="daemon") as exc:
        require_lm_runtime(tasks, assume_yes=True, host_ram_bytes=host_gib * 1024**3)
    assert "NVIDIA" not in str(exc.value)  # a dead daemon is not reported as a missing GPU runtime
    assert builds == []


def test_ram_floor_rejects_a_small_host_and_accepts_a_large_one():
    with pytest.raises(LmPrerequisiteError, match="64"):
        require_ram(original_preset("nlp"), available=8 * 1024**3)
    require_ram(original_preset("nlp"), available=int(72 * 1024**3))
