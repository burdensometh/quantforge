
"""Validate a JSONL feed before changing a calibration checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from ..graph.contracts import QuantForgeError, fail, strict_loads
from ..graph.execute import DENSE_V1, bind_inputs, check_dense_rounding, evaluate
from ..graph.model import Graph
from .samples import EMPTY_PREFIX, MAX_SAMPLE_BYTES, Sample, extend_prefix, sample_digest


@dataclass(frozen=True, slots=True)
class InvalidRow:
    line: int
    code: str
    location: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "code": self.code,
            "location": self.location,
            "detail": self.detail,
        }


@dataclass(frozen=True, slots=True)
class FeedScan:
    graph_digest: str
    lines: int
    blank: int
    accepted: int
    rejected: int
    prefix: str
    issues: tuple[InvalidRow, ...]

    @property
    def valid(self) -> bool:
        return self.rejected == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_digest": self.graph_digest,
            "lines": self.lines,
            "blank": self.blank,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "valid": self.valid,
            "accepted_prefix": self.prefix,
            "issues": [issue.to_dict() for issue in self.issues],
        }


@dataclass(frozen=True, slots=True)
class _Raw:
    line: int
    raw: bytes
    truncated: bool


def _all_lines(source: BinaryIO) -> Iterator[_Raw]:
    number = 0
    cutoff = MAX_SAMPLE_BYTES + 1
    while block := source.readline(cutoff):
        number += 1
        too_long = len(block) > MAX_SAMPLE_BYTES
        yield _Raw(number, block, too_long)
        if too_long and not block.endswith(b"\n"):
            while tail := source.readline(cutoff):
                if tail.endswith(b"\n"):
                    break


def scan_feed(graph: Graph, source: BinaryIO, label: str, *, evaluate_graph: bool = False,
              max_issues: int = 20, dense_rounding: str = DENSE_V1) -> FeedScan:
    if type(max_issues) is not int or not 0 <= max_issues <= 1024:
        fail("bounds", "scan-feed.max-issues", "expected integer from 0 through 1024")
    dense_rounding = check_dense_rounding(dense_rounding)
    counts = {"blank": 0, "accepted": 0, "rejected": 0}
    issues = []
    prefix = EMPTY_PREFIX
    lines = 0
    for row in _all_lines(source):
        lines = row.line
        location = f"{label}:{row.line}"
        try:
            if row.truncated:
                fail("capacity", location, f"sample line exceeds {MAX_SAMPLE_BYTES} bytes")
            if not row.raw.strip():
                counts["blank"] += 1
                continue
            sample = Sample.from_value(strict_loads(row.raw, location), location)
            bound = bind_inputs(graph.inputs, sample.inputs, location)
            if evaluate_graph:
                evaluate(graph, bound, dense_rounding=dense_rounding)
            prefix = extend_prefix(prefix, sample_digest(sample.reference, bound))
            counts["accepted"] += 1
        except QuantForgeError as exc:
            counts["rejected"] += 1
            if len(issues) < max_issues:
                issues.append(InvalidRow(row.line, exc.code, exc.location, exc.detail))
    return FeedScan(graph.digest, lines, counts["blank"], counts["accepted"], counts["rejected"],
                    prefix, tuple(issues))


def scan_file(graph: Graph, path: str | Path, *, evaluate_graph: bool = False,
              max_issues: int = 20, dense_rounding: str = DENSE_V1) -> FeedScan:
    with Path(path).open("rb") as stream:
        return scan_feed(graph, stream, str(path), evaluate_graph=evaluate_graph,
                         max_issues=max_issues, dense_rounding=dense_rounding)
