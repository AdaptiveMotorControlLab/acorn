"""Save and load a training run directory.

Core training returns a :class:`~acorn.train.result.TrainResult` in memory and
never writes files. :func:`save_run` writes one to a run directory and
:func:`load_run` reads it back, so a run can be resumed, plotted, or shared.

Run directory layout::

    out_dir/
        checkpoint.pt              model weights, recipe, dataset keys
        metrics.json               TrainResult.metrics
        history.jsonl              one JSON record per training log entry
        decoder_<key>_best.pt      fitted per-dataset decoder weights (motor runs)
        <dataset key>/plot_data/   motor plot payload
            manifest.json
            seen.npz               seen-day trial predictions
            unseen.npz             unseen-day trial predictions
        ctc_export_manifest.json   language runs: logits export index
        <dataset key>_logits.pt    language runs: per-dataset logits bundle
        lm_metrics.json            language runs: language-model rescoring metrics

Directories written by earlier releases (older file names, manifest keys, dataset keys and
metric names; see :mod:`acorn.utils.legacy`) are read transparently.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from acorn.train.result import TrainResult
from acorn.utils.history import HISTORY_FILENAME, append_history
from acorn.utils.legacy import (
    LEGACY_PLOT_TAGS,
    normalize_dataset_key,
    normalize_metrics,
    normalize_plot_payload,
)

__all__ = [
    "PLOT_DATA_DIRNAME",
    "load_checkpoint",
    "load_run",
    "save_day_npz",
    "save_run",
]

PLOT_DATA_DIRNAME = "plot_data"
_PLOT_TAGS = ("seen", "unseen")
_LEGACY_TAG_BY_NEW = {new: old for old, new in LEGACY_PLOT_TAGS.items()}
_EXPORT_MANIFEST = "ctc_export_manifest.json"
_LM_METRICS = "lm_metrics.json"


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_day_npz(path: str | Path, payload: dict[str, Any]) -> None:
    """Write one day's plot payload as a compressed ``.npz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def save_run(result: TrainResult, out_dir: str | Path) -> Path:
    """Write ``result`` to ``out_dir``: checkpoint, metrics, history, decoders, plots, export.

    Parameters
    ----------
    result : TrainResult
        Output of :func:`acorn.train_model`.
    out_dir : str or Path
        Run directory; created if missing.

    Returns
    -------
    Path
        ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = dict(result.metrics)
    torch.save(
        {
            "mode": metrics.get("mode"),
            "recipe": metrics.get("recipe"),
            "model": result.model.state_dict(),
            "datasets": metrics.get("datasets"),
        },
        out_dir / "checkpoint.pt",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    for record in result.history:
        append_history(out_dir, record)
    for key, decoder in result.decoders.items():
        torch.save(decoder.state_dict(), out_dir / f"decoder_{key}_best.pt")
    plots = result.plots or {}
    export = plots.get("export")
    if export is not None:
        _save_sequence_export(out_dir, export)
        lm = export.get("lm")
        if isinstance(lm, dict):
            (out_dir / _LM_METRICS).write_text(
                json.dumps(lm, indent=2, default=str), encoding="utf-8"
            )
    for key, payload in plots.items():
        if key == "export":
            continue
        _save_plot_payload(out_dir / key / PLOT_DATA_DIRNAME, payload)
    return out_dir


def _save_plot_payload(plot_dir: Path, payload: dict[str, Any]) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    manifest = payload.get("manifest")
    if manifest is not None:
        (plot_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str), encoding="utf-8"
        )
    for tag in _PLOT_TAGS:
        day = payload.get(tag)
        if day is not None:
            save_day_npz(plot_dir / f"{tag}.npz", day)


def _save_sequence_export(out_dir: Path, export: dict[str, Any]) -> None:
    sessions = export.get("sessions") or {}
    entries = []
    for entry in export.get("datasets") or []:
        key = entry["session_key"]
        bundle = sessions.get(key)
        written = dict(entry)
        if bundle is not None:
            dest = out_dir / f"{key}_logits.pt"
            torch.save(bundle, dest)
            written["path"] = dest.name
        entries.append(written)
    manifest = {"schema": export.get("schema"), "datasets": entries}
    (out_dir / _EXPORT_MANIFEST).write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_checkpoint(out_dir: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Return the ``checkpoint.pt`` dict (``mode``, ``recipe``, ``model``, ``datasets``).

    Dataset keys saved by earlier releases are normalized. The ``model`` entry is
    the raw state dict; loading it into a model renames legacy ``ds_<key>`` entries.
    """
    ckpt = torch.load(Path(out_dir) / "checkpoint.pt", map_location=map_location, weights_only=True)
    datasets = ckpt.get("datasets")
    if isinstance(datasets, (list, tuple)):
        ckpt["datasets"] = [normalize_dataset_key(key) for key in datasets]
    return ckpt


def load_run(
    out_dir: str | Path,
    *,
    model: Any | None = None,
    config: Any | None = None,
    map_location: str = "cpu",
) -> TrainResult:
    """Read a run directory written by :func:`save_run` (or by an earlier release).

    Parameters
    ----------
    out_dir : str or Path
        Run directory.
    model : torch.nn.Module, optional
        A model built for the same recipe and datasets. When given, the saved
        weights are loaded into it and it becomes ``result.model``. Without it,
        ``result.model`` is ``None`` (the checkpoint does not store the
        hyperparameters needed to rebuild the graph); use :func:`load_checkpoint`
        for the raw state dict.
    config : TrainConfig or SequenceTrainConfig, optional
        The configuration the run was trained with. The model is rebuilt from it
        (as :func:`acorn.load_pretrained` does), the weights are loaded, and a
        time-bin run's fitted decoders are rebuilt from ``decoder_<key>_best.pt``,
        so the result is ready to evaluate, in eval mode, on ``map_location``.
        Mutually exclusive with ``model``.
    map_location : str, optional
        Device for tensors read from disk; with ``config`` also the device of
        the rebuilt model and decoders.

    Returns
    -------
    TrainResult
        ``metrics`` (legacy names upgraded), ``history``, and ``plots``: motor runs get
        ``plots[<dataset key>] = {"manifest", "seen", "unseen"}``; language runs get
        ``plots["export"]``. ``decoders`` stays empty because decoder weights are
        stored as ``decoder_<key>_best.pt`` state dicts, not modules (unless ``config`` is
        given).

    Raises
    ------
    FileNotFoundError
        If ``out_dir`` has no ``metrics.json``.
    """
    out_dir = Path(out_dir)
    metrics_path = out_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"No metrics.json in {out_dir}; not a run directory.")
    metrics = normalize_metrics(json.loads(metrics_path.read_text(encoding="utf-8")))

    decoders: dict[str, Any] = {}
    if config is not None:
        if model is not None:
            raise ValueError("Pass either model or config, not both.")
        model, decoders = _rebuild(out_dir, config, map_location)
    elif model is not None:
        ckpt = load_checkpoint(out_dir, map_location=map_location)
        model.load_state_dict(ckpt["model"])

    plots: dict[str, Any] = {}
    for child in sorted(out_dir.iterdir()):
        plot_dir = child / PLOT_DATA_DIRNAME
        if child.is_dir() and plot_dir.is_dir():
            plots[normalize_dataset_key(child.name)] = _load_plot_payload(plot_dir)
    export = _load_sequence_export(out_dir, map_location)
    if export is not None:
        plots["export"] = export

    return TrainResult(
        model=model,
        decoders=decoders,
        metrics=metrics,
        history=_load_history(out_dir),
        plots=plots,
    )


def _rebuild(out_dir: Path, config: Any, device: str) -> tuple[Any, dict[str, Any]]:
    """Model (weights loaded, eval mode) and fitted decoders for ``config`` from ``out_dir``."""
    from acorn.models.registry import get_recipe, get_sequence_recipe
    from acorn.pretrained import _attach_sequence, _attach_timebin, _build_multi
    from acorn.train.sequence.config import SequenceTrainConfig
    from acorn.utils.device import activate_torch_device, resolve_device

    target = resolve_device(device)
    activate_torch_device(target)
    decoders: dict[str, Any] = {}
    state = load_checkpoint(out_dir)["model"]
    if isinstance(config, SequenceTrainConfig):
        model = _attach_sequence(_build_multi(get_sequence_recipe(config.recipe), config), config)
    else:
        spec = get_recipe(config.recipe)
        model = _attach_timebin(
            _build_multi(spec, config), config, _saved_widths(state, config.dataset_keys)
        )
    model.load_state_dict(state)
    model.to(target).eval()
    if not isinstance(config, SequenceTrainConfig):
        for key in config.dataset_keys:
            decoders[key] = _load_decoder(out_dir, key, spec, config, target)
            model.set_session_decoder(key, decoders[key])
    return model, decoders


def _saved_widths(state: dict[str, Any], keys: list[str]) -> dict[str, int]:
    """Input width (neurons) of each session, read from the saved weights.

    Datasets without ``expected_n_neurons`` (e.g. Perich) still carry it in the per-session
    input layer's weight, or in the CEBRA ``_extra_state`` for a single-session estimator run.
    """
    widths: dict[str, int] = {}
    for key in keys:
        for name in (f"ds_{key}", key):
            weight = state.get(f"encoder.cebra.session_layer.session_dict.{name}.weight")
            if weight is not None:
                widths[key] = int(weight.shape[1])
                break
    extra = state.get("_extra_state")
    if isinstance(extra, dict) and len(keys) == 1 and "num_neurons" in extra:
        widths.setdefault(keys[0], int(extra["num_neurons"]))
    return widths


def _load_decoder(out_dir: Path, key: str, spec: Any, config: Any, device: Any) -> Any:
    from acorn.data.registry import get_dataset
    from acorn.eval.decoder_probe import build_probe_decoder, decoder_overrides

    decoder = build_probe_decoder(
        spec.decoder_cls,
        {**(spec.decoder_kwargs or {}), **decoder_overrides(config.to_legacy_dict())},
        embedding_dim=config.embedding_dim,
        n_labels=len(get_dataset(key).label_names),
        device=device,
        window_size=config.window,
        decoder_adv=config.decoder_adv,
        mlp_decoder=config.mlp_decoder,
    )
    state = torch.load(out_dir / f"decoder_{key}_best.pt", map_location="cpu", weights_only=True)
    decoder.load_state_dict(state)
    return decoder.to(device).eval()


def _load_history(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / HISTORY_FILENAME
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _load_npz(path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with np.load(path, allow_pickle=True) as loaded:
        for name in loaded.files:
            array = loaded[name]
            out[name] = array[()] if array.ndim == 0 else array
    return out


def _load_plot_payload(plot_dir: Path) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    manifest_path = plot_dir / "manifest.json"
    if manifest_path.is_file():
        raw["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    for tag in _PLOT_TAGS:
        for stem in (tag, _LEGACY_TAG_BY_NEW[tag]):
            npz_path = plot_dir / f"{stem}.npz"
            if npz_path.is_file():
                raw[tag] = _load_npz(npz_path)
                break
    return normalize_plot_payload(raw)


def _load_sequence_export(out_dir: Path, map_location: str) -> dict[str, Any] | None:
    manifest_path = out_dir / _EXPORT_MANIFEST
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sessions: dict[str, Any] = {}
    for entry in manifest.get("datasets") or []:
        rel = entry.get("path")
        if rel and (out_dir / rel).is_file():
            sessions[entry["session_key"]] = torch.load(
                out_dir / rel, map_location=map_location, weights_only=True
            )
    export: dict[str, Any] = {
        "schema": manifest.get("schema"),
        "datasets": list(manifest.get("datasets") or []),
        "sessions": sessions,
    }
    lm_path = out_dir / _LM_METRICS
    if lm_path.is_file():
        export["lm"] = json.loads(lm_path.read_text(encoding="utf-8"))
    return export
