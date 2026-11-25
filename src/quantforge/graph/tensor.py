
"""Float vectors and the two supported physical Dense layouts."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable

from .contracts import array, enum_text, fail, fields, finite, integer, member

MAX_VECTOR_WIDTH = 16_384
MAX_WEIGHT_ELEMENTS = 2_000_000
LAYOUTS = ("out-in", "in-out")
Vector = tuple[float, ...]
IntVector = tuple[int, ...]


def width(value: Any, location: str) -> int:
    return integer(value, location, minimum=1, maximum=MAX_VECTOR_WIDTH)


def vector(value: Any, expected: int, location: str) -> Vector:
    if not isinstance(value, (list, tuple)):
        fail("type", location, "expected a vector")
    if len(value) != expected:
        fail("width", location, f"expected {expected} entries, got {len(value)}")
    return tuple(finite(entry, member(location, pos)) for pos, entry in enumerate(value))


def checked_fsum(terms: Iterable[float], location: str) -> float:
    try:
        total = math.fsum(terms)
    except (ValueError, OverflowError):
        fail("float-overflow", location, "floating accumulation did not yield a finite value")
    if not math.isfinite(total):
        fail("float-overflow", location, "floating accumulation did not yield a finite value")
    return total


@dataclass(frozen=True, slots=True)
class DenseWeights:
    layout: str
    rows: tuple[Vector, ...]

    @property
    def input_width(self) -> int:
        return len(self.rows[0]) if self.layout == "out-in" else len(self.rows)

    @property
    def output_width(self) -> int:
        return len(self.rows) if self.layout == "out-in" else len(self.rows[0])

    @property
    def output_axis(self) -> int:
        return 0 if self.layout == "out-in" else 1

    def channels(self) -> tuple[Vector, ...]:
        if self.layout == "out-in":
            return self.rows
        return tuple(tuple(column) for column in zip(*self.rows, strict=True))

    def coefficient(self, output: int, input_index: int) -> float:
        if self.layout == "out-in":
            return self.rows[output][input_index]
        return self.rows[input_index][output]

    def to_dict(self) -> dict[str, Any]:
        return {"layout": self.layout, "rows": [list(row) for row in self.rows]}

    @classmethod
    def from_dict(cls, value: Any, location: str) -> DenseWeights:
        obj = fields(value, location, {"layout", "rows"})
        layout = enum_text(obj["layout"], member(location, "layout"), LAYOUTS)
        row_path = member(location, "rows")
        raw = array(obj["rows"], row_path, minimum=1)
        row_count = width(len(raw), row_path)
        col_count = width(len(array(raw[0], member(row_path, 0))), member(row_path, 0))
        if row_count * col_count > MAX_WEIGHT_ELEMENTS:
            fail("capacity", row_path, f"limit is {MAX_WEIGHT_ELEMENTS} coefficients")
        rows = tuple(vector(row, col_count, member(row_path, pos)) for pos, row in enumerate(raw))
        return cls(layout, rows)
