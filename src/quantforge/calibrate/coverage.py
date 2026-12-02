
"""Read-only coverage projections shared by analysis and inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..graph.contracts import boolean, fail, fields, identifier, integer, member
from ..graph.model import Graph
from .range import Range
from .state import Calibration


@dataclass(frozen=True, slots=True)
class Coverage:
    signal: str
    width: int
    observed: Range
    samples: int
    output: bool

    @property
    def expected(self) -> int:
        return self.samples * self.width

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal": self.signal,
            "width": self.width,
            "observed": self.observed.to_dict(),
            "samples": self.samples,
            "output": self.output,
        }

    @classmethod
    def from_dict(cls, value: Any, location: str) -> Coverage:
        obj = fields(value, location, {"signal", "width", "observed", "samples", "output"})
        signal = identifier(obj["signal"], member(location, "signal"))
        width = integer(obj["width"], member(location, "width"), minimum=1)
        samples = integer(obj["samples"], member(location, "samples"), minimum=0)
        observed = Range.from_dict(obj["observed"], member(location, "observed"))
        output = boolean(obj["output"], member(location, "output"))
        row = cls(signal, width, observed, samples, output)
        if row.observed.count != row.expected:
            fail("coverage", location, "observation count disagrees with sample width")
        return row


def project(graph: Graph, calibration: Calibration) -> tuple[Coverage, ...]:
    calibration.check_graph(graph)
    outputs = set(graph.outputs)
    return tuple(
        Coverage(
            signal,
            graph.widths[signal],
            calibration.signals[signal],
            calibration.sample_count(signal, "coverage"),
            signal in outputs,
        )
        for signal in graph.signal_names
    )
