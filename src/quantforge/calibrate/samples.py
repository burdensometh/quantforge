
"""Streaming sample documents and v1 accepted-prefix evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Mapping

from ..graph.contracts import content_digest, fail, fields, identifier, strict_loads
from ..graph.tensor import Vector
from .weights import WEIGHT_FIELD, parse_weight

MAX_SAMPLE_BYTES = 8 * 1024 * 1024
EMPTY_PREFIX = content_digest({"sample-prefix": 1})


@dataclass(frozen=True, slots=True)
class Sample:
    inputs: Any
    reference: str | None = None
    location: str = "sample"
    #: Explicit non-negative integer row weight. ``None`` means an ordinary
    #: v1 row without a weight; weighted streams resolve it to one.
    weight: int | None = None

    def __post_init__(self) -> None:
        if self.weight is not None:
            parse_weight(self.weight, f"{self.location}.{WEIGHT_FIELD}")

    @classmethod
    def from_value(cls, value: Any, location: str = "sample") -> Sample:
        if isinstance(value, dict):
            if "id" in value and isinstance(value["id"], str):
                obj = fields(value, location, {"inputs", "id"}, {WEIGHT_FIELD})
                weight = (None if WEIGHT_FIELD not in obj
                          else parse_weight(obj[WEIGHT_FIELD], f"{location}.{WEIGHT_FIELD}"))
                return cls(obj["inputs"], identifier(obj["id"], f"{location}.id"), location, weight)
            if WEIGHT_FIELD in value:
                weight = parse_weight(value[WEIGHT_FIELD], f"{location}.{WEIGHT_FIELD}")
                inputs = {key: entry for key, entry in value.items() if key != WEIGHT_FIELD}
                return cls(inputs, None, location, weight)
        return cls(value, None, location)


def input_document(inputs: Mapping[str, Vector]) -> dict[str, list[float]]:
    return {name: list(values) for name, values in inputs.items()}


def sample_digest(reference: str | None, inputs: Mapping[str, Vector],
                  weight: int | None = None) -> str:
    document: dict[str, Any] = {"id": reference, "inputs": input_document(inputs)}
    if weight is not None:
        document[WEIGHT_FIELD] = weight
    return content_digest(document)


def extend_prefix(previous: str, current: str) -> str:
    return content_digest([previous, current])


def read_stream(stream: BinaryIO, label: str) -> Iterator[Sample]:
    row_number = 0
    while raw := stream.readline(MAX_SAMPLE_BYTES + 1):
        row_number += 1
        location = f"{label}:{row_number}"
        if len(raw) > MAX_SAMPLE_BYTES:
            fail("capacity", location, f"sample line exceeds {MAX_SAMPLE_BYTES} bytes")
        if not raw.strip():
            continue
        yield Sample.from_value(strict_loads(raw, location), location)


def read_samples(path: str | Path) -> Iterator[Sample]:
    with Path(path).open("rb") as stream:
        yield from read_stream(stream, str(path))
