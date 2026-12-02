
"""Streaming sample documents and v1 accepted-prefix evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator, Mapping

from ..graph.contracts import content_digest, fail, fields, identifier, strict_loads
from ..graph.tensor import Vector

MAX_SAMPLE_BYTES = 8 * 1024 * 1024
EMPTY_PREFIX = content_digest({"sample-prefix": 1})
EMPTY_EVALUATION_PREFIX = content_digest({"evaluation-prefix": 1})


@dataclass(frozen=True, slots=True)
class Sample:
    inputs: Any
    reference: str | None = None
    location: str = "sample"

    @classmethod
    def from_value(cls, value: Any, location: str = "sample") -> Sample:
        if isinstance(value, dict) and "id" in value and isinstance(value["id"], str):
            obj = fields(value, location, {"inputs", "id"})
            return cls(obj["inputs"], identifier(obj["id"], f"{location}.id"), location)
        return cls(value, None, location)


def input_document(inputs: Mapping[str, Vector]) -> dict[str, list[float]]:
    return {name: list(values) for name, values in inputs.items()}


def sample_digest(reference: str | None, inputs: Mapping[str, Vector]) -> str:
    return content_digest({"id": reference, "inputs": input_document(inputs)})


def extend_prefix(previous: str, current: str) -> str:
    return content_digest([previous, current])


def evaluation_prefix(samples: Iterable[Sample]) -> str:
    """Digest the ordered evaluation inputs, including each row's declared id.

    The chain changes when a row is added, removed, reordered or its inputs or
    id change, so a report carrying it proves which ordered feed produced it.
    """
    prefix = EMPTY_EVALUATION_PREFIX
    for sample in samples:
        prefix = extend_prefix(prefix, sample_digest(sample.reference, sample.inputs))
    return prefix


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
