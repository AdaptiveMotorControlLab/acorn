"""Perich reaching sessions from DANDI 000688 (one spec per recording).

Session keys follow the paper's TASK-SUBJECT order: ``perich_co_c_1`` is the first
CO-C session. The on-disk folders keep the ``SUBJECT-TASK`` names (``C-CO``).
"""

from __future__ import annotations

from acorn.data.aliases import normalize_dataset_key
from acorn.data.registry import CURSOR_LABEL_NAMES, DatasetSpec

# Sessions per subject-task group. The keys are the on-disk folder names under
# ``perich/`` (SUBJECT-TASK). Registry keys are 1-based: ``perich_co_c_1`` is session
# index 0 of ``C-CO``.
PERICH_DAYS: dict[str, int] = {
    "C-CO": 53,
    "C-RT": 15,
    "J-CO": 3,
    "T-CO": 6,
    "T-RT": 6,
    "M-CO": 22,
    "M-RT": 6,
}

# On-disk folder -> canonical key slug (paper TASK-SUBJECT order).
_TASK_TO_SLUG = {
    "C-CO": "co_c",
    "C-RT": "rt_c",
    "J-CO": "co_j",
    "T-CO": "co_t",
    "T-RT": "rt_t",
    "M-CO": "co_m",
    "M-RT": "rt_m",
}
_SLUG_TO_TASK = {slug: task for task, slug in _TASK_TO_SLUG.items()}


def perich_key(task: str, session_index: int) -> str:
    """Registry key for the on-disk group ``task`` (e.g. ``C-CO``) and 0-based session index."""
    return f"perich_{_TASK_TO_SLUG[task]}_{session_index + 1}"


def perich_paper_name(task: str, session_index: int) -> str:
    """Display name in TASK-SUBJECT order, e.g. ``CO-C 1``."""
    subject, task_name = task.split("-")
    return f"{task_name}-{subject} {session_index + 1}"


def parse_perich_key(key: str) -> tuple[str, int]:
    """Return ``(group, session_index)`` for a ``perich_*`` registry key.

    ``group`` is the on-disk folder name (``C-CO``). Legacy keys such as
    ``perich_c_co_1`` and paper names such as ``CO-C 1`` are accepted.
    """
    key = normalize_dataset_key(key)
    if not key.startswith("perich_"):
        raise ValueError(f"Not a Perich dataset key: {key!r}")
    prefix, n_str = key.rsplit("_", 1)
    slug = prefix.removeprefix("perich_")
    if slug not in _SLUG_TO_TASK:
        raise ValueError(f"Unknown Perich task slug in key {key!r}")
    return _SLUG_TO_TASK[slug], int(n_str) - 1


def _build_perich_specs() -> dict[str, DatasetSpec]:
    specs: dict[str, DatasetSpec] = {}
    for task, n_sessions in PERICH_DAYS.items():
        plot_type = "co_reach" if task.endswith("CO") else "rt_reach"
        for session_index in range(n_sessions):
            key = perich_key(task, session_index)
            paper_name = perich_paper_name(task, session_index)
            specs[key] = DatasetSpec(
                key=key,
                paper_name=paper_name,
                dataset_group="perich",
                xds_name=key,
                num_days=1,
                use_smooth=False,
                xds_smooth=False,
                gdrive_url=None,
                plot_type=plot_type,
                panel="P",
                title=paper_name,
                label_names=tuple(CURSOR_LABEL_NAMES),
                expected_n_neurons=None,
                file_type="nwb",
                pos_dims=(0, 1),
            )
    return specs


PERICH_SPECS: dict[str, DatasetSpec] = _build_perich_specs()
