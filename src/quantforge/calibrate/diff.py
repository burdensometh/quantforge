
"""Compare v1 calibration snapshots by identity and observed range.

Prefix digests are deliberately compared as whole ordered identities.
They cannot establish which particular row diverged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.model import Graph
from .range import Range
from .state import Calibration


@dataclass(frozen=True, slots=True)
class RangeDelta:
    name: str
    previous: Range
    current: Range

    @property
    def relation(self) -> str:
        prior = self.previous
        now = self.current
        if prior.empty and now.empty:
            return "empty"
        if prior.empty:
            return "populated"
        if now.empty:
            return "cleared"
        assert prior.low is not None and prior.high is not None
        assert now.low is not None and now.high is not None
        if prior.low == now.low and prior.high == now.high:
            return "equal-bounds"
        if now.low <= prior.low and now.high >= prior.high:
            return "expanded"
        if prior.low <= now.low and prior.high >= now.high:
            return "contracted"
        if prior.high < now.low or now.high < prior.low:
            return "disjoint"
        return "shifted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.name,
            "relation": self.relation,
            "previous": self.previous.to_dict(),
            "current": self.current.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CalibrationDelta:
    previous_digest: str
    current_digest: str
    previous_status: str
    current_status: str
    previous_samples: int
    current_samples: int
    matched_prefix: bool
    changed: tuple[RangeDelta, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_digest": self.previous_digest,
            "current_digest": self.current_digest,
            "previous_status": self.previous_status,
            "current_status": self.current_status,
            "previous_samples": self.previous_samples,
            "current_samples": self.current_samples,
            "matched_prefix": self.matched_prefix,
            "changed": [entry.to_dict() for entry in self.changed],
        }


def diff_calibration(graph: Graph, previous: Calibration, current: Calibration) -> CalibrationDelta:
    graph = previous.check_graph(graph)
    current.check_graph(graph)
    changed = tuple(
        RangeDelta(name, previous.signals[name], current.signals[name])
        for name in graph.signal_names
        if previous.signals[name] != current.signals[name]
    )
    return CalibrationDelta(previous.digest, current.digest, previous.status, current.status,
                            previous.samples, current.samples, previous.prefix == current.prefix,
                            changed)
