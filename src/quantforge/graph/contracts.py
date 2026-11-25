
"""Validation and canonical values shared by graph and artifact contracts."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from typing import Any, NoReturn
import re


class QuantForgeError(ValueError):
    """Base class for actionable product errors."""

    def __init__(self, code: str, location: str, detail: str) -> None:
        self.code = code
        self.location = location
        self.detail = detail
        super().__init__(f"{code} at {location}: {detail}")


def fail(code: str, location: str, detail: str) -> NoReturn:
    raise QuantForgeError(code, location, detail)


def member(location: str, key: str | int) -> str:
    if isinstance(key, int):
        return f"{location}[{key}]"
    return f"{location}.{key}"


def fields(value: Any, location: str, required: set[str],
           optional: set[str] | None = None) -> dict[str, Any]:
    if not isinstance(value, dict):
        fail("type", location, "expected an object")
    if any(not isinstance(key, str) for key in value):
        fail("type", location, "object keys must be strings")
    missing = required.difference(value)
    extra = value.keys() - required - (optional or set())
    if missing:
        fail("missing", location, ", ".join(sorted(missing)))
    if extra:
        fail("unknown", location, ", ".join(sorted(extra)))
    return value


def array(value: Any, location: str, *, length: int | None = None,
          minimum: int = 0) -> list[Any]:
    if not isinstance(value, list):
        fail("type", location, "expected an array")
    if length is not None and len(value) != length:
        fail("length", location, f"expected {length} entries, got {len(value)}")
    if len(value) < minimum:
        fail("length", location, f"expected at least {minimum} entries")
    return value


def integer(value: Any, location: str, *, minimum: int | None = None,
            maximum: int | None = None) -> int:
    if type(value) is not int:
        fail("type", location, "expected an integer")
    if minimum is not None and value < minimum:
        fail("bounds", location, f"value is below {minimum}")
    if maximum is not None and value > maximum:
        fail("bounds", location, f"value is above {maximum}")
    return value


def finite(value: Any, location: str) -> float:
    if type(value) not in (int, float):
        fail("type", location, "expected a real number")
    try:
        result = float(value)
    except OverflowError:
        fail("number", location, "number exceeds binary64 range")
    if not math.isfinite(result):
        fail("number", location, "expected a finite number")
    return 0.0 if result == 0 else result


def boolean(value: Any, location: str) -> bool:
    if type(value) is not bool:
        fail("type", location, "expected a boolean")
    return value


def string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value:
        fail("type", location, "expected nonempty text")
    return value


_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,95}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def identifier(value: Any, location: str) -> str:
    result = string(value, location)
    if _IDENTIFIER.fullmatch(result) is None:
        fail("identifier", location, "expected a letter followed by letters, digits, dot, dash or underscore")
    return result


def digest_text(value: Any, location: str) -> str:
    result = string(value, location)
    if _SHA256.fullmatch(result) is None:
        fail("digest", location, "expected a lowercase SHA-256")
    return result


def enum_text(value: Any, location: str, choices: tuple[str, ...]) -> str:
    result = string(value, location)
    if result not in choices:
        fail("unsupported", location, f"expected one of {', '.join(choices)}")
    return result


def unique(values: list[str] | tuple[str, ...], location: str) -> None:
    seen = set()
    for value in values:
        if value in seen:
            fail("duplicate", location, value)
        seen.add(value)


def exact_keys(entries: dict[str, Any], keys: set[str], location: str) -> None:
    if entries.keys() != keys:
        missing = sorted(keys.difference(entries))
        extra = sorted(entries.keys() - keys)
        fail("coverage", location, f"missing={missing}, extra={extra}")


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("ascii")


def content_digest(value: Any) -> str:
    return sha256(json_bytes(value)).hexdigest()


def strict_loads(raw: bytes | str, location: str) -> Any:
    def keyed(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                fail("duplicate-key", location, key)
            result[key] = value
        return result

    def constant(token: str) -> NoReturn:
        fail("number", location, f"invalid JSON constant {token}")

    try:
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        return json.loads(decoded, object_pairs_hook=keyed, parse_constant=constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        fail("json", location, str(exc))
    except QuantForgeError:
        raise
    except ValueError as exc:
        fail("json", location, str(exc))
