
"""Independently audit the compiler's symmetric-int8 artifacts.

The audit starts with the float graph and frozen ranges. It computes
expected coefficients and biases without calling the compiler, its
scale selector, its ratio builder or its rounding routines.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from ..calibrate import Calibration
from ..graph.contracts import fail
from ..graph.model import Graph
from ..quant import IntModel
from .analyze import check_pair


@dataclass(frozen=True, slots=True)
class ParameterMismatch:
    location: str
    expected: int | float | str
    actual: int | float | str

    def to_dict(self) -> dict[str, Any]:
        return {"location": self.location, "expected": self.expected, "actual": self.actual}


class _Audit:
    def __init__(self, max_examples: int) -> None:
        self.limit = max_examples
        self.mismatches = 0
        self.checked = 0
        self.examples: list[ParameterMismatch] = []

    def check(self, location: str, expected: int | float | str, actual: int | float | str) -> None:
        self.checked += 1
        if expected != actual:
            self.mismatches += 1
            if len(self.examples) < self.limit:
                self.examples.append(ParameterMismatch(location, expected, actual))


@dataclass(frozen=True, slots=True)
class CompilationAudit:
    model_digest: str
    calibration_digest: str
    checked: int
    mismatches: int
    examples: tuple[ParameterMismatch, ...]

    @property
    def matched(self) -> bool:
        return self.mismatches == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_digest": self.model_digest,
            "calibration_digest": self.calibration_digest,
            "parameters_checked": self.checked,
            "mismatches": self.mismatches,
            "matched": self.matched,
            "examples": [issue.to_dict() for issue in self.examples],
        }


def _target_scale(low: float, high: float, location: str) -> float:
    extent = max(-min(0.0, low), max(0.0, high))
    if extent == 0:
        return 1.0
    candidate = float(Fraction(extent) / 127)
    if candidate == 0 or not math.isfinite(candidate * 127):
        fail("scale", location, "reference scale is unrepresentable")
    return candidate


def _code(value: float, scale: Fraction) -> int:
    raw = round(Fraction(value) / scale)
    if raw < -127:
        return -127
    if raw > 127:
        return 127
    return raw


def audit_compilation(graph: Graph, frozen: Calibration, executable: IntModel, *,
                      max_examples: int = 20) -> CompilationAudit:
    if type(max_examples) is not int or not 0 <= max_examples <= 1024:
        fail("bounds", "audit-compile.max-examples", "expected integer from 0 through 1024")
    frozen.require_frozen(graph)
    check_pair(graph, executable)
    audit = _Audit(max_examples)
    audit.check("calibration_digest", frozen.digest, executable.calibration_digest)
    expected_scales = {}
    for name in graph.signal_names:
        stats = frozen.signals[name]
        assert stats.low is not None and stats.high is not None
        location = f"scales.{name}"
        scale = _target_scale(stats.low, stats.high, location)
        expected_scales[name] = Fraction(scale)
        audit.check(location, scale, executable.scales[name])
    for node, compiled in zip(graph.nodes, executable.nodes, strict=True):
        source = node.weights
        if source is None:
            continue
        params = compiled.dense
        assert params is not None
        name = node.name
        axis = 0 if source.layout == "out-in" else 1
        audit.check(f"nodes.{name}.source_axis", axis, params.source_axis)
        for channel in range(source.output_width):
            location = f"nodes.{name}.channels[{channel}]"
            weights = tuple(source.coefficient(channel, pos) for pos in range(source.input_width))
            expected_scale = _target_scale(min(weights), max(weights), f"{location}.scale")
            scale = Fraction(expected_scale)
            audit.check(f"{location}.scale", expected_scale, params.weight_scales[channel])
            bias_scale = expected_scales[compiled.inputs[0]] * scale
            reference_bias = round(Fraction(node.bias[channel]) / bias_scale)
            audit.check(f"{location}.bias", reference_bias, params.bias[channel])
            for index, (wanted, stored) in enumerate(zip(weights, params.weights[channel], strict=True)):
                audit.check(f"{location}.codes[{index}]", _code(wanted, scale), stored)
        if params.fallback is not None:
            audit.check(f"nodes.{name}.fallback.source_axis", axis, params.source_axis)
            for channel in range(source.output_width):
                location = f"nodes.{name}.fallback.channels[{channel}]"
                weights = tuple(source.coefficient(channel, pos)
                                for pos in range(source.input_width))
                audit.check(f"{location}.bias", node.bias[channel],
                            params.fallback.bias[channel])
                for index, (wanted, stored) in enumerate(
                        zip(weights, params.fallback.weights[channel], strict=True)):
                    audit.check(f"{location}.weights[{index}]", wanted, stored)
    return CompilationAudit(executable.digest, frozen.digest, audit.checked, audit.mismatches,
                            tuple(audit.examples))
