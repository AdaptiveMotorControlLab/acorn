"""Library logger: NullHandler by default, INFO when asked, no core prints."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import torch

from acorn.eval import decoder_probe
from acorn.eval.decoder_probe import evaluate_embedding_decoders
from acorn.log import PROGRESS, ensure_console_logging, get_logger, set_verbosity, tqdm, trange

_REPO = Path(__file__).resolve().parents[1]
_PRINT_STMT_RE = re.compile(r"(?m)^\s*print\(")


def test_acorn_logger_has_null_handler():
    logger = logging.getLogger("acorn")
    assert any(isinstance(handler, logging.NullHandler) for handler in logger.handlers)
    assert get_logger() is logger
    assert get_logger("acorn.eval.decoder_probe").name == "acorn.eval.decoder_probe"


@pytest.fixture
def acorn_logger():
    """The package logger, with its level and handlers restored after the test."""
    logger = logging.getLogger("acorn")
    previous_level, previous_handlers = logger.level, list(logger.handlers)
    yield logger
    logger.handlers[:] = previous_handlers
    logger.setLevel(previous_level)


def test_set_verbosity_accepts_names_and_numbers_and_rejects_unknown_names(acorn_logger):
    set_verbosity("INFO")
    assert acorn_logger.level == logging.INFO
    set_verbosity(logging.WARNING)
    assert acorn_logger.level == logging.WARNING
    set_verbosity("debug")
    assert acorn_logger.level == logging.DEBUG
    with pytest.raises(ValueError):
        set_verbosity("LOUD")


def test_set_verbosity_in_a_with_block_restores_the_previous_level(acorn_logger):
    set_verbosity("ERROR")
    with set_verbosity("PROGRESS"):
        assert acorn_logger.level == PROGRESS
    assert acorn_logger.level == logging.ERROR


def test_ensure_console_logging_is_idempotent_and_keeps_an_explicit_level(acorn_logger):
    acorn_logger.setLevel(logging.NOTSET)
    ensure_console_logging()
    assert [h for h in acorn_logger.handlers if type(h) is logging.StreamHandler]
    n_handlers = len(acorn_logger.handlers)
    ensure_console_logging()
    assert len(acorn_logger.handlers) == n_handlers
    assert acorn_logger.level == logging.INFO  # the default when nothing was chosen

    set_verbosity("WARNING")
    ensure_console_logging()
    assert acorn_logger.level == logging.WARNING  # an explicit level is kept
    ensure_console_logging("INFO")
    assert acorn_logger.level == logging.INFO


class _FakeDecoder:
    best_epoch_ = 1
    best_val_r2_ = 0.5

    def score(self, *_args, **_kwargs):
        return 0.42


class _FakeModel:
    def set_session_decoder(self, _key, _decoder):
        return None


def _tiny_bundles() -> dict:
    return {
        "s": {
            "train_x": torch.zeros(4, 2),
            "train_y": torch.zeros(4, 1),
            "test_x": torch.zeros(4, 2),
            "test_y": torch.zeros(4, 1),
            "n_labels": 1,
            "num_days": 1,
            "dataset_name": "fake",
            "use_smooth": True,
            "xds_smooth": False,
            "showcase_unseen_day": 0,
        }
    }


def _run_evaluate(monkeypatch) -> None:
    monkeypatch.setattr(decoder_probe, "train_session_decoder", lambda *_a, **_k: _FakeDecoder())
    monkeypatch.setattr(
        decoder_probe,
        "encode_full_trajectory",
        lambda *_a, **_k: torch.zeros(4, 2),
    )
    evaluate_embedding_decoders(
        _FakeModel(),
        loader=None,
        bundles=_tiny_bundles(),
        device=torch.device("cpu"),
        n_decoder_steps=1,
        decoder_val_checkpoint=False,
    )


def _records(caplog, name):
    return [record for record in caplog.records if record.name == name]


def test_evaluate_emits_at_info_and_is_silent_at_warning(caplog, monkeypatch):
    with caplog.at_level(logging.INFO, logger="acorn.eval.decoder_probe"):
        _run_evaluate(monkeypatch)
    assert _records(caplog, "acorn.eval.decoder_probe")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="acorn.eval.decoder_probe"):
        _run_evaluate(monkeypatch)
    assert not _records(caplog, "acorn.eval.decoder_probe")


def test_decoder_fit_follows_logger_level(caplog):
    from acorn.models.decoder_base import BaseGRUDecoder

    dec = BaseGRUDecoder(embedding_dim=8, hidden=16, n_labels=2, window_size=8)
    x = torch.randn(32, 8)
    y = torch.randn(32, 2)
    with caplog.at_level(logging.INFO, logger="acorn.models.decoder_base"):
        dec.fit(x, y, seed=0, keep_best=True, n_train_steps=4)
    assert _records(caplog, "acorn.models.decoder_base")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="acorn.models.decoder_base"):
        dec.fit(x, y, seed=0, keep_best=True, n_train_steps=4)
    assert not _records(caplog, "acorn.models.decoder_base")


def test_no_print_in_library_package():
    root = _REPO / "acorn"
    hits: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel == "data/consent.py":
            continue
        if rel.startswith(("lm/sidecar/", "_vendor/")):
            continue
        text = path.read_text(encoding="utf-8")
        for match in _PRINT_STMT_RE.finditer(text):
            line_no = text[: match.start()].count("\n") + 1
            hits.append(f"{rel}:{line_no}")
    assert hits == [], "print( in acorn/ (consent, sidecar and _vendor are allowed):\n" + "\n".join(
        hits
    )


def test_vendored_xds_loader_routes_its_chatter_to_the_logger(capsys, caplog):
    """The XDS notices ("The new bin size is ...", "Trials with nan timings ...") stay off stdout."""
    import ast

    from acorn._vendor.xds.xds_python import xds, xds_utils

    for module in (xds, xds_utils):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        prints = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ]
        assert prints == [], f"{Path(module.__file__).name} prints on lines {prints}"

    with caplog.at_level(logging.DEBUG, logger="acorn.data.xds"):
        xds._say(f"The new bin size is {0.05:.4f} s")
        xds_utils._say(
            "Thresholds for spike detections were not extracted as a field in this dataset"
        )
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    records = [r for r in caplog.records if r.name == "acorn.data.xds"]
    assert [r.levelno for r in records] == [logging.DEBUG, logging.DEBUG]
    assert records[0].getMessage() == "The new bin size is 0.0500 s"


def _bars_are_drawn() -> tuple[bool, bool]:
    results = []
    for factory, arg in ((tqdm, range(2)), (trange, 2)):
        bar = factory(arg)
        results.append(not bar.disable)
        bar.close()
    return results[0], results[1]


def test_progress_bars_and_lines_follow_the_package_log_level(acorn_logger):
    set_verbosity("INFO")
    assert _bars_are_drawn() == (True, True)
    bar = tqdm(range(2), disable=True)
    assert bar.disable is True  # an explicit disable always wins
    bar.close()

    set_verbosity("WARNING")
    assert _bars_are_drawn() == (False, False)

    # PROGRESS keeps the bars but drops the INFO lines
    set_verbosity("PROGRESS")
    assert acorn_logger.level == logging.INFO + 5
    assert not acorn_logger.isEnabledFor(logging.INFO)
    assert acorn_logger.isEnabledFor(logging.WARNING)
    assert _bars_are_drawn() == (True, True)
    # train_model calls ensure_console_logging(); it must not lift PROGRESS back to INFO.
    ensure_console_logging()
    assert acorn_logger.level == logging.INFO + 5

    # ERROR is fully quiet: no bars, no INFO or WARNING lines (train_model's R^2 is a warning)
    set_verbosity("ERROR")
    assert not acorn_logger.isEnabledFor(logging.WARNING)
    assert _bars_are_drawn() == (False, False)
    # the XDS loader's logger sits under "acorn", so it follows the same level
    assert not logging.getLogger("acorn.data.xds").isEnabledFor(logging.DEBUG)


def test_jupyter_draws_only_the_outermost_bar(monkeypatch, acorn_logger):
    import acorn.log as log

    set_verbosity("PROGRESS")
    # Outside Jupyter nested bars are drawn and keep tqdm's default refresh rate.
    monkeypatch.setattr(log, "_in_jupyter", lambda: False)
    with trange(3) as outer, trange(3, leave=False) as inner:
        assert outer.disable is False and inner.disable is False
        assert inner.mininterval == 0.1
    # In Jupyter a nested bar would print a new line per update: only the outer one is drawn.
    monkeypatch.setattr(log, "_in_jupyter", lambda: True)
    with trange(3) as outer, trange(3, leave=False) as inner:
        assert outer.disable is False and inner.disable is True
        assert outer.mininterval == 1.0
    # Once the outer bar is closed, the next bar is an outermost bar again.
    with trange(3) as again:
        assert again.disable is False
    with tqdm(range(3), disable=False) as forced:
        assert forced.disable is False
