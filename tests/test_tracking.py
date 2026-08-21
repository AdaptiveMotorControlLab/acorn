"""Optional MLflow tracking: no-op without mlflow, artifact failures warn."""

from __future__ import annotations

from acorn.utils.tracking import log_run


def test_log_run_skips_when_mlflow_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _blocked(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise ImportError("blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked)
    assert log_run({"seed": 1}, {"r2_mean_holdout": 0.5}) is None


def test_log_run_logs_scalars(monkeypatch):
    logged = {"params": None, "metrics": None, "artifact": None}

    class _Run:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeMlflow:
        @staticmethod
        def start_run(run_name=""):
            return _Run()

        @staticmethod
        def log_params(params):
            logged["params"] = params

        @staticmethod
        def log_metrics(metrics):
            logged["metrics"] = metrics

        @staticmethod
        def log_artifact(path):
            logged["artifact"] = path

    import acorn.utils.tracking as tracking

    monkeypatch.setitem(__import__("sys").modules, "mlflow", _FakeMlflow)
    tracking.log_run(
        {"seed": 42, "dataset_keys": ["jango"], "nested": {"a": 1}},
        {
            "r2_mean_holdout": 0.5,
            "r2_mean_overall_all_days": 0.4,
            "per_dataset": {"jango": {"r2_holdout": 0.6, "r2_train": 0.7}},
            "checkpoint_path": "/tmp/ckpt.pt",
        },
    )
    assert logged["params"]["seed"] == "42"
    assert logged["params"]["dataset_keys"] == "jango"
    assert "nested" not in logged["params"]
    assert logged["metrics"]["r2_mean_holdout"] == 0.5
    assert logged["metrics"]["jango.r2_holdout"] == 0.6
    assert logged["artifact"] == "/tmp/ckpt.pt"


def test_log_run_skips_non_numeric_metric(monkeypatch, capsys):
    class _Run:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeMlflow:
        @staticmethod
        def start_run(run_name=""):
            return _Run()

        @staticmethod
        def log_params(params):
            return None

        @staticmethod
        def log_metrics(metrics):
            return None

        @staticmethod
        def log_artifact(path):
            return None

    monkeypatch.setitem(__import__("sys").modules, "mlflow", _FakeMlflow)
    from acorn.utils.tracking import log_run as _log

    _log({"seed": 1}, {"r2_mean_holdout": "not-a-float"})
    out = capsys.readouterr().out
    assert "skipped non-numeric metric" in out
    assert "r2_mean_holdout" in out


def test_log_artifact_oserror_warns(monkeypatch, capsys):
    class _Run:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeMlflow:
        @staticmethod
        def start_run(run_name=""):
            return _Run()

        @staticmethod
        def log_params(params):
            return None

        @staticmethod
        def log_metrics(metrics):
            return None

        @staticmethod
        def log_artifact(path):
            raise OSError("missing file")

    monkeypatch.setitem(__import__("sys").modules, "mlflow", _FakeMlflow)
    from acorn.utils.tracking import log_run as _log

    _log({"seed": 1}, {"checkpoint_path": "/no/such.pt"})
    err = capsys.readouterr().out
    assert "skipped log_artifact" in err
