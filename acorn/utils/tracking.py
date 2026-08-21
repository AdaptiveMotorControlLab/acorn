"""Optional experiment tracking (local MLflow).

``log_run`` is a no-op when ``mlflow`` is not installed, so first-time users can
train without any tracking dependency. Install with::

    uv pip install -e ".[tracking]"
"""

from __future__ import annotations

from typing import Any


def log_run(config: dict[str, Any] | Any, metrics: dict[str, Any]) -> None:
    """Log hyperparameters and scalar metrics to a local MLflow store (``./mlruns``).

    Silently skips if ``mlflow`` is not installed.
    """
    try:
        import mlflow
    except ImportError:
        return

    params: dict[str, Any]
    if hasattr(config, "to_legacy_dict"):
        params = config.to_legacy_dict()
    elif hasattr(config, "model_dump"):
        params = config.model_dump()
    elif isinstance(config, dict):
        params = dict(config)
    else:
        params = {"config": str(config)}

    # Flatten a few nested / list values so MLflow can store them as params.
    flat_params: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, list | tuple):
            flat_params[key] = ",".join(str(v) for v in value)
        elif isinstance(value, dict):
            continue
        elif value is None:
            flat_params[key] = "None"
        else:
            flat_params[key] = value

    scalar_metrics: dict[str, float] = {}
    for key in ("r2_mean_holdout", "r2_mean_overall_all_days", "encoder_best_val_loss"):
        if key in metrics and metrics[key] is not None:
            try:
                scalar_metrics[key] = float(metrics[key])
            except (TypeError, ValueError):
                print(f"[tracking] skipped non-numeric metric {key!r}: {metrics[key]!r}")
    per_dataset = metrics.get("per_dataset") or {}
    for ds_key, ds_metrics in per_dataset.items():
        if not isinstance(ds_metrics, dict):
            continue
        for metric_key in ("r2_holdout", "r2_overall_all_days", "r2_train"):
            if metric_key in ds_metrics and ds_metrics[metric_key] is not None:
                try:
                    scalar_metrics[f"{ds_key}.{metric_key}"] = float(ds_metrics[metric_key])
                except (TypeError, ValueError):
                    print(
                        f"[tracking] skipped non-numeric metric "
                        f"{ds_key}.{metric_key!s}: {ds_metrics[metric_key]!r}"
                    )

    with mlflow.start_run(run_name=f"acorn_{params.get('seed', '')}"):
        mlflow.log_params({k: str(v) for k, v in flat_params.items()})
        if scalar_metrics:
            mlflow.log_metrics(scalar_metrics)
        checkpoint = metrics.get("checkpoint_path")
        if checkpoint:
            try:
                mlflow.log_artifact(str(checkpoint))
            except Exception as exc:
                is_mlflow = type(exc).__name__ == "MlflowException" or type(
                    exc
                ).__module__.startswith("mlflow")
                if isinstance(exc, OSError | ValueError) or is_mlflow:
                    print(f"[tracking] skipped log_artifact {checkpoint!r}: {exc}")
                else:
                    raise
