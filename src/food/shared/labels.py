"""The evidence label of a figure, and the rule for a figure worked out from others: it takes the weakest label of its inputs."""

from __future__ import annotations

ORDER = ("MEASURED", "ASSUMED", "PREDICTED", "UNKNOWN")  # strongest first


def weakest(*labels: str | None) -> str:
    """The weakest of the labels; a missing label (None) is UNKNOWN."""
    return ORDER[max(ORDER.index(label) if label in ORDER else len(ORDER) - 1 for label in labels)]
