"""Public LM prerequisite errors."""

from __future__ import annotations


class LmPrerequisiteError(RuntimeError):
    """Docker, NVIDIA runtime, or RAM is insufficient for LM rescoring."""
