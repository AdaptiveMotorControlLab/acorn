"""Synthetic on-disk fixtures for sequence dataset loaders (no Dryad)."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io as sio
import torch

from acorn.data.sequence.loaders.nlp10 import Nlp10Loader
from acorn.data.sequence.loaders.nlp21 import Nlp21Loader
from acorn.data.sequence.loaders.speech24 import Speech24Loader
from acorn.data.sequence.loaders.speech45 import Speech45Loader
from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY


def _spec(key: str, n_features: int | None):
    return SEQUENCE_DATASET_REGISTRY[key].model_copy(update={"expected_n_features": n_features})


def test_nlp21_splits_are_independent(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "acorn.data.sequence.loaders.nlp21.confirm_and_download", lambda *a, **k: None
    )
    f = 8
    t = 12

    def write_mat(path: Path, blocks: list[int]):
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(blocks)
        xs = np.empty((1, n), dtype=object)
        sents = np.empty((1, n), dtype=object)
        bl = np.empty((1, n), dtype=object)
        for i, b in enumerate(blocks):
            xs[0, i] = np.random.randn(t, f).astype(np.float32)
            sents[0, i] = ">ab"
            bl[0, i] = b
        sio.savemat(path, {"tx_feats": xs, "sentences": sents, "blocks": bl})

    write_mat(tmp_path / "seed_model_training_data/mat/d0.mat", [0, 1, 2])
    write_mat(tmp_path / "online_evaluation_data/no_recalibration/mat/d1.mat", [0, 1])
    write_mat(tmp_path / "online_evaluation_data/recalibration/mat/d2.mat", [0, 3])
    loader = Nlp21Loader(data_dir=tmp_path, spec=_spec("nlp21", f), assume_yes=True)
    session = loader.load()
    assert session.n_features == f
    assert session.task_key == "nlp"
    train = loader.train_split()
    validation = loader.validation_split()
    test = loader.test_split()
    assert len(train.features) == 2
    assert len(validation.features) >= 1
    assert len(test.features) >= len(validation.features)
    assert loader.validation_split() is not loader.test_split()


def test_nlp10_slow_time_and_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "acorn.data.sequence.loaders.nlp10.confirm_and_download", lambda *a, **k: None
    )
    f, t = 8, 16

    def write_day(day: int, texts: list[str], blocks: list[int], excluded: list[int]):
        folder = tmp_path / "Datasets" / f"day{day:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        n = len(texts)
        cube = np.random.randn(n, t, f).astype(np.float32)
        sio.savemat(
            folder / "sentences.mat",
            {
                "intendedText": np.array([[s] for s in texts], dtype=object),
                "neuralActivityCube": cube,
                "numTimeBinsPerSentence": np.array([[t]] * n),
                "sentenceBlockNums": np.array([[b] for b in blocks]),
                "excludedSentences": np.array([[e] for e in excluded]),
            },
        )

    # Days 0 and 5 are the only usable days (2 trials each). Days 1-4 exist so
    # rglob indices reach FINAL_DAY=5; they are fully excluded.
    write_day(0, ["hello", "a cat"], [1, 2], [0, 0])
    for day in range(1, 5):
        write_day(day, ["skip"], [1], [1])
    write_day(5, ["hello", "a cat"], [1, 2], [0, 0])
    loader = Nlp10Loader(data_dir=tmp_path, spec=_spec("nlp10", f), assume_yes=True)
    session = loader.load()
    assert session.n_features == f
    assert loader.train_split().features[0].shape[0] == t // 2
    assert len(loader.train_split().features) == 1
    assert len(loader.validation_split().features) == 2
    assert len(loader.test_split().features) == 3
    assert loader.validation_split() is not loader.test_split()


def test_speech24_feature_slice(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "acorn.data.sequence.loaders.speech24.confirm_and_download", lambda *a, **k: None
    )
    t = 10

    def write_session(path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        n = 2
        tx1 = np.empty((1, n), dtype=object)
        sp = np.empty((1, n), dtype=object)
        for i in range(n):
            tx1[0, i] = np.random.randn(t, 256).astype(np.float32)
            sp[0, i] = np.random.randn(t, 256).astype(np.float32)
        sio.savemat(
            path,
            {
                "tx1": tx1,
                "spikePow": sp,
                "sentenceText": np.array(["hi", "bye"]),
                "blockIdx": np.array([1, 1]),
            },
        )

    write_session(tmp_path / "train" / "s0.mat")
    write_session(tmp_path / "test" / "s0.mat")

    def fake_g2p(_text: str) -> list[str]:
        return ["HH", "AY", "SIL"]

    loader = Speech24Loader(
        data_dir=tmp_path, spec=_spec("speech24", 256), assume_yes=True, g2p_fn=fake_g2p
    )
    session = loader.load()
    assert session.n_features == 256
    assert session.task_key == "speech"
    assert session.validation is not session.test
    assert len(loader.validation_split().features) == len(loader.test_split().features)


def test_speech45_hdf5_schema(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "acorn.data.sequence.loaders.speech45.confirm_and_download", lambda *a, **k: None
    )
    f, t = 8, 12
    root = tmp_path / "hdf5_data_final" / "t15.2023.08.11"
    root.mkdir(parents=True)

    def write_h5(name: str, block: int):
        with h5py.File(root / name, "w") as fh:
            g = fh.create_group("trial_0000")
            g.create_dataset("input_features", data=np.random.randn(t, f).astype(np.float32))
            g.create_dataset("seq_class_ids", data=np.array([1, 2, 3], dtype=np.int64))
            g.attrs["n_time_steps"] = t
            g.attrs["seq_len"] = 3
            g.attrs["block_num"] = block

    write_h5("data_train.hdf5", 1)
    write_h5("data_val.hdf5", 2)
    loader = Speech45Loader(data_dir=tmp_path, spec=_spec("speech45", f), assume_yes=True)
    session = loader.load()
    assert session.n_features == f
    assert session.validation is not session.test
    assert len(loader.train_split().features) == 1
    assert len(loader.test_split().features) == 1


def _download_attempts(monkeypatch, dest: Path, ready) -> int:
    """How many times ``confirm_and_download`` tries to reach Dryad for ``dest``."""
    from acorn.data.download import confirm_and_download

    attempts: list[int] = []

    def fail(*_a, **_k):
        attempts.append(1)
        raise AssertionError("download attempted")

    monkeypatch.setattr("acorn.data.download._oauth_token", lambda: "test-token")
    monkeypatch.setattr("acorn.data.download.urllib.request.urlopen", fail)
    try:
        confirm_and_download(
            dest,
            source="dryad",
            doi="10.5061/dryad.example",
            size_hint_gb=0.01,
            assume_yes=True,
            ready=ready,
        )
    except AssertionError as err:
        if "download attempted" not in str(err):
            raise
    return len(attempts)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _nlp21_tree(root: Path) -> Path:
    for rel in (
        "seed_model_training_data/mat",
        "online_evaluation_data/no_recalibration/mat",
        "online_evaluation_data/recalibration/mat",
    ):
        _touch(root / rel / "d0.mat")
    return root


def _speech45_tree(root: Path, *, first_session_has_val: bool = True) -> Path:
    sessions = root / "hdf5_data_final"
    _touch(sessions / "t15.2023.08.11" / "data_train.hdf5")
    if first_session_has_val:
        _touch(sessions / "t15.2023.08.11" / "data_val.hdf5")
    for i in range(22):
        _touch(sessions / f"sess{i:02d}" / "data_train.hdf5")
        _touch(sessions / f"sess{i:02d}" / "data_val.hdf5")
    return root


def test_a_complete_download_is_not_fetched_again_for_every_loader(tmp_path, monkeypatch):
    from acorn.data.sequence.loaders.nlp10 import is_ready as nlp10_ready
    from acorn.data.sequence.loaders.nlp21 import is_ready as nlp21_ready
    from acorn.data.sequence.loaders.speech24 import is_ready as speech24_ready
    from acorn.data.sequence.loaders.speech45 import is_ready as speech45_ready

    nlp10 = tmp_path / "nlp10"
    for day in range(10):
        _touch(nlp10 / "Datasets" / f"day{day:02d}" / "sentences.mat")
    speech24 = tmp_path / "speech24"
    for i in range(12):
        _touch(speech24 / "train" / f"s{i}.mat")
    _touch(speech24 / "test" / "s0.mat")

    complete = {
        "nlp21": (_nlp21_tree(tmp_path / "nlp21"), nlp21_ready),
        "nlp10": (nlp10, nlp10_ready),
        "speech24": (speech24, speech24_ready),
        "speech45": (_speech45_tree(tmp_path / "speech45"), speech45_ready),
        # only the sessions after the first (sorted) one are required to carry a validation file
        "speech45 (first session without val)": (
            _speech45_tree(tmp_path / "speech45_b", first_session_has_val=False),
            speech45_ready,
        ),
    }
    for name, (dest, ready) in complete.items():
        assert ready(dest), name
        assert _download_attempts(monkeypatch, dest, ready) == 0, name


def test_an_incomplete_download_is_fetched(tmp_path, monkeypatch):
    from acorn.data.sequence.loaders.nlp21 import is_ready as nlp21_ready
    from acorn.data.sequence.loaders.speech45 import is_ready as speech45_ready

    unrelated = tmp_path / "already"  # has files, but not the dataset
    _touch(unrelated / "marker.txt")
    partial_nlp21 = tmp_path / "partial"  # only one of the three folders
    _touch(partial_nlp21 / "seed_model_training_data" / "mat" / "d0.mat")
    bare_speech45 = tmp_path / "speech45_bare"
    (bare_speech45 / "hdf5_data_final").mkdir(parents=True)

    for dest, ready in (
        (unrelated, nlp21_ready),
        (partial_nlp21, nlp21_ready),
        (bare_speech45, speech45_ready),
    ):
        assert _download_attempts(monkeypatch, dest, ready) == 1, dest.name


def test_speech24_g2p_is_constructed_once_and_reused(monkeypatch):
    """The G2p model is built lazily and cached (``g2p_en`` is stubbed: no NLTK data, no network)."""
    import types

    from acorn.data.sequence.loaders import speech24

    constructed = {"n": 0}

    class FakeG2p:
        def __init__(self):
            constructed["n"] += 1

        def __call__(self, text):
            return ["HH", "AH0", "L", "OW1"]

    fake_module = types.ModuleType("g2p_en")
    fake_module.G2p = FakeG2p
    monkeypatch.setitem(sys.modules, "g2p_en", fake_module)
    monkeypatch.setattr(speech24, "_G2P", None)
    first = speech24._g2p_phonemes("hello")
    second = speech24._g2p_phonemes("hello")
    assert constructed["n"] == 1
    assert first == second
    assert first


def test_extract_7z_flattens_nested_folder(tmp_path):
    import py7zr

    from acorn.data.download import _extract

    nested = tmp_path / "src" / "Jango_ISO_2015"
    nested.mkdir(parents=True)
    (nested / "day0.mat").write_bytes(b"ok")
    (nested / "load_helper.py").write_text("print(1)\n")
    src_archive = tmp_path / "Jango_ISO_2015.7z"
    with py7zr.SevenZipFile(src_archive, "w") as zf:
        zf.write(nested / "day0.mat", "Jango_ISO_2015/day0.mat")
        zf.write(nested / "load_helper.py", "Jango_ISO_2015/load_helper.py")
    dest = tmp_path / "Jango_ISO_2015_raw"
    dest.mkdir()
    archive = dest / src_archive.name
    archive.write_bytes(src_archive.read_bytes())
    _extract(archive, dest, None)
    assert (dest / "day0.mat").read_bytes() == b"ok"
    assert (dest / "load_helper.py").is_file()
    assert not (dest / "Jango_ISO_2015").exists()


def test_extract_only_skips_bundled_extras(tmp_path):
    from acorn.data.download import _extract_zip

    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("Datasets/day00/sentences.mat", b"ok")
        zf.writestr("BigramLM/lm.bin", b"skip")
        zf.writestr("RNNTrainingSteps/model.bin", b"skip")
    dest = tmp_path / "out"
    dest.mkdir()
    _extract_zip(archive, dest, ("Datasets/",))
    assert (dest / "Datasets" / "day00" / "sentences.mat").is_file()
    assert not (dest / "BigramLM").exists()
    assert not (dest / "RNNTrainingSteps").exists()


def test_download_declined_raises(tmp_path, monkeypatch):
    from acorn.data.download import DownloadDeclined, confirm_and_download

    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "n")
    with pytest.raises(DownloadDeclined):
        confirm_and_download(
            tmp_path / "empty",
            source="dryad",
            doi="10.5061/dryad.example",
            size_hint_gb=0.01,
            assume_yes=False,
            ready=lambda dest: False,
        )


def test_dryad_filename_downloads_only_named_file(tmp_path, monkeypatch):
    from acorn.data.download import confirm_and_download

    fetched: list[str] = []

    def fake_json(url, doi, dest_dir):
        if "versions" in url:
            return {
                "_embedded": {"stash:versions": [{"_links": {"stash:files": {"href": "/files"}}}]}
            }
        return {
            "_embedded": {
                "stash:files": [
                    {
                        "path": "needed.tar.gz",
                        "_links": {"stash:download": {"href": "/dl/needed"}},
                    },
                    {
                        "path": "skip.bin",
                        "_links": {"stash:download": {"href": "/dl/skip"}},
                    },
                ]
            }
        }

    def fake_retrieve(url, dest, *, token=None):
        fetched.append(url)
        assert token == "test-token"
        Path(dest).write_bytes(b"x")

    monkeypatch.setattr("acorn.data.download._get_json", fake_json)
    monkeypatch.setattr("acorn.data.download._oauth_token", lambda: "test-token")
    monkeypatch.setattr("acorn.data.download._download_to", fake_retrieve)
    monkeypatch.setattr("acorn.data.download._extract", lambda *_a, **_k: None)
    confirm_and_download(
        tmp_path / "new",
        source="dryad",
        doi="10.5061/dryad.example",
        dryad_filename="needed.tar.gz",
        size_hint_gb=0.01,
        assume_yes=True,
        ready=lambda dest: False,
    )
    assert fetched == ["https://datadryad.org/dl/needed"]


def test_dryad_download_verifies_listing_digest(tmp_path, monkeypatch):
    import hashlib

    from acorn.data.download import DryadDownloadError, confirm_and_download

    payload = b"dryad-bytes"
    digest = hashlib.sha256(payload).hexdigest()

    def fake_json(url, doi, dest_dir):
        if "versions" in url:
            return {
                "_embedded": {"stash:versions": [{"_links": {"stash:files": {"href": "/files"}}}]}
            }
        return {
            "_embedded": {
                "stash:files": [
                    {
                        "path": "needed.bin",
                        "size": len(payload),
                        "digest": digest,
                        "digestType": "sha-256",
                        "_links": {"stash:download": {"href": "/dl/needed"}},
                    }
                ]
            }
        }

    def fake_retrieve(url, dest, *, token=None):
        Path(dest).write_bytes(payload)

    monkeypatch.setattr("acorn.data.download._get_json", fake_json)
    monkeypatch.setattr("acorn.data.download._oauth_token", lambda: "test-token")
    monkeypatch.setattr("acorn.data.download._download_to", fake_retrieve)
    monkeypatch.setattr("acorn.data.download._extract", lambda *_a, **_k: None)
    dest = tmp_path / "ok"
    confirm_and_download(
        dest,
        source="dryad",
        doi="10.5061/dryad.example",
        dryad_filename="needed.bin",
        size_hint_gb=0.01,
        assume_yes=True,
        ready=lambda _d: False,
    )
    assert (dest / "needed.bin").read_bytes() == payload

    def fake_bad(url, dest, *, token=None):
        Path(dest).write_bytes(b"x" * len(payload))

    monkeypatch.setattr("acorn.data.download._download_to", fake_bad)
    dest_bad = tmp_path / "bad"
    with pytest.raises(DryadDownloadError, match="sha-256 mismatch"):
        confirm_and_download(
            dest_bad,
            source="dryad",
            doi="10.5061/dryad.example",
            dryad_filename="needed.bin",
            size_hint_gb=0.01,
            assume_yes=True,
            ready=lambda _d: False,
        )
    assert not (dest_bad / "needed.bin").exists()


def test_redirect_drops_authorization_when_host_changes():
    import urllib.request

    from acorn.data.download import _DropAuthOnForeignRedirect

    handler = _DropAuthOnForeignRedirect()
    req = urllib.request.Request(
        "https://datadryad.org/api/v2/files/1/download",
        headers={"Authorization": "Bearer secret", "User-Agent": "t"},
    )
    new = handler.redirect_request(
        req,
        fp=None,
        code=302,
        msg="Found",
        headers={"Location": "https://bucket.s3.amazonaws.com/file?X-Amz-Algorithm=AWS4"},
        newurl="https://bucket.s3.amazonaws.com/file?X-Amz-Algorithm=AWS4",
    )
    assert new is not None
    assert "Authorization" not in dict(new.header_items())
    same = handler.redirect_request(
        req,
        fp=None,
        code=302,
        msg="Found",
        headers={"Location": "https://datadryad.org/next"},
        newurl="https://datadryad.org/next",
    )
    assert same is not None
    assert dict(same.header_items()).get("Authorization") == "Bearer secret"


def test_infer_n_features_rejects_mixed_widths():
    from acorn.data.sequence.collate import SequenceSplit
    from acorn.data.sequence.nlp_mat import infer_n_features

    split = SequenceSplit(
        features=[
            np.zeros((4, 6), dtype=np.float32),
            np.zeros((4, 8), dtype=np.float32),
        ],
        labels=[np.array([1], dtype=np.int64), np.array([1], dtype=np.int64)],
    )
    with pytest.raises(ValueError, match="mixed feature widths"):
        infer_n_features(split, expected=None, key="nlp21")


def test_collate_rejects_mixed_feature_widths():
    from acorn.data.sequence.collate import collate_fn

    xs = [torch.zeros(3, 4), torch.zeros(2, 6)]
    ys = [torch.tensor([1]), torch.tensor([2])]
    with pytest.raises(ValueError, match="mixed feature widths"):
        collate_fn(list(zip(xs, ys, strict=True)))


def test_empty_label_trials_are_kept():
    from acorn.data.sequence.collate import SequenceSplit, collate_fn
    from acorn.data.sequence.nlp_mat import infer_n_features

    split = SequenceSplit(
        features=[np.zeros((8, 6), dtype=np.float32)],
        labels=[np.zeros((0,), dtype=np.int64)],
    )
    assert infer_n_features(split, expected=6, key="nlp21") == 6
    x_pad, y_pad, in_len, tgt_len = collate_fn(
        [(torch.zeros(8, 6), torch.zeros(0, dtype=torch.long))]
    )
    assert in_len.tolist() == [8]
    assert tgt_len.tolist() == [0]
    assert y_pad.shape == (1, 0)


def test_demo_session_never_calls_dryad(monkeypatch):
    from acorn.data.sequence.loaders import load_sequence_session
    from acorn.data.sequence.registry import SEQUENCE_DATASET_REGISTRY
    from acorn.train.sequence.config import SequenceTrainConfig

    def _boom(*args, **kwargs):
        raise AssertionError("Dryad")

    monkeypatch.setattr("acorn.data.download.confirm_and_download", _boom)
    session = load_sequence_session("demo")
    assert session.session_key == "demo"
    assert session.n_features == SEQUENCE_DATASET_REGISTRY["demo"].expected_n_features
    cfg = SequenceTrainConfig(dataset_keys=["demo"])
    assert cfg.dataset_keys == ["demo"]


def test_sequence_split_cache_write_is_atomic(tmp_path, monkeypatch):
    from acorn.data.sequence.cache import load_split, save_split
    from acorn.data.sequence.collate import SequenceSplit

    split = SequenceSplit(
        features=[np.arange(6, dtype=np.float32).reshape(3, 2)],
        labels=[np.array([1, 2, 3], dtype=np.int64)],
    )
    path = tmp_path / "nlp_trials.npz"
    save_split(path, split)
    loaded = load_split(path)
    assert loaded is not None
    np.testing.assert_array_equal(loaded.features[0], split.features[0])
    np.testing.assert_array_equal(loaded.labels[0], split.labels[0])
    assert not list(tmp_path.glob("*.tmp"))

    original = path.read_bytes()

    def _boom(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(np, "savez_compressed", _boom)
    with pytest.raises(RuntimeError, match="disk full"):
        save_split(path, split)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))

    fresh = tmp_path / "other_trials.npz"
    with pytest.raises(RuntimeError, match="disk full"):
        save_split(fresh, split)
    assert not fresh.exists()
    assert not list(tmp_path.glob("*.tmp"))
