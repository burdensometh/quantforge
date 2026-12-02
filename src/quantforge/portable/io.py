
"""Canonical versioned envelopes and atomic local file replacement."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Callable

from ..graph.contracts import content_digest, digest_text, fail, fields
from ..graph.contracts import integer, json_bytes, strict_loads

MAX_DOCUMENT_BYTES = 128 * 1024 * 1024
WriteHook = Callable[[str, Path, Path], None]


@dataclass(frozen=True, slots=True)
class Envelope:
    kind: str
    digest: str
    payload: Any
    version: int = 1

    def to_bytes(self) -> bytes:
        return json_bytes({
            "version": self.version,
            "kind": self.kind,
            "digest": self.digest,
            "payload": self.payload,
        }) + b"\n"


def envelope(kind: str, payload: Any, *, version: int = 1) -> Envelope:
    return Envelope(kind, content_digest(payload), payload, version)


def read_document(path: str | Path) -> Any:
    target = Path(path)
    with target.open("rb") as stream:
        raw = stream.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES:
        fail("capacity", str(target), f"document exceeds {MAX_DOCUMENT_BYTES} bytes")
    return strict_loads(raw, str(target))


def read_envelope(path: str | Path, kind: str, *,
                  versions: tuple[int, ...] = (1, 2)) -> Envelope:
    location = str(path)
    obj = fields(read_document(path), location, {"kind", "version", "digest", "payload"})
    version = integer(obj["version"], f"{location}.version", minimum=1, maximum=2)
    if version not in versions:
        fail("version", location, f"supported versions are {', '.join(map(str, versions))}")
    if obj["kind"] != kind:
        fail("kind", location, f"expected {kind}")
    digest = digest_text(obj["digest"], f"{location}.digest")
    try:
        calculated = content_digest(obj["payload"])
    except (ValueError, OverflowError, RecursionError) as exc:
        fail("canonical-json", location, str(exc))
    if digest != calculated:
        fail("checksum", location, "payload digest disagrees with the envelope")
    return Envelope(kind, digest, obj["payload"], version)


def _sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_bytes(path: str | Path, data: bytes, *, hook: WriteHook | None = None) -> str:
    target = Path(path)
    if len(data) > MAX_DOCUMENT_BYTES:
        fail("capacity", str(target), f"document exceeds {MAX_DOCUMENT_BYTES} bytes")
    staged = None
    try:
        with NamedTemporaryFile(mode="wb", dir=target.parent,
                                prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
            staged = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if hook is not None:
            hook("before-replace", target, staged)
        os.replace(staged, target)
        _sync_directory(target.parent)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return sha256(data).hexdigest()


def write_document(path: str | Path, value: Any, *, hook: WriteHook | None = None) -> str:
    return atomic_bytes(path, json_bytes(value) + b"\n", hook=hook)


def write_envelope(path: str | Path, kind: str, payload: Any,
                   *, hook: WriteHook | None = None, version: int = 1) -> str:
    record = envelope(kind, payload, version=version)
    atomic_bytes(path, record.to_bytes(), hook=hook)
    return record.digest
