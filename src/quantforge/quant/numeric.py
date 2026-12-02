
"""Symmetric v1 scales, exact binary64 ratios and integer rounding."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence

from ..graph.contracts import fail, finite, integer

QMIN = -127
QMAX = 127
BIAS_MIN = -(1 << 63)
BIAS_MAX = (1 << 63) - 1
SCHEME = "symmetric-int8"
ROUNDING = "nearest-even"

# A signal scale is either one scale shared by every channel (legacy v1
# scalar form) or an ordered tuple with one scale per channel, in channel
# order.  The tuple form is what enables per-channel Add merges.
ScaleSpec = float | tuple[float, ...]


def scale_at(spec: ScaleSpec, channel: int) -> float:
    """Return the scale for ``channel``; a scalar spec broadcasts to all."""
    if isinstance(spec, tuple):
        return spec[channel]
    return spec


def scale_width(spec: ScaleSpec) -> int | None:
    """Return the declared channel count of a vector scale, else ``None``."""
    return len(spec) if isinstance(spec, tuple) else None


def scale_value(value: Any, location: str) -> float:
    scale = finite(value, location)
    if scale <= 0:
        fail("scale", location, "expected a positive finite scale")
    if not math.isfinite(scale * QMAX):
        fail("scale", location, "int8 endpoint is outside finite binary64")
    return scale


def choose_scale(magnitude: float, location: str) -> float:
    if magnitude == 0:
        return 1.0
    return scale_value(magnitude / QMAX, location)


def exact_float(value: float) -> Fraction:
    return Fraction(*value.as_integer_ratio())


def nearest_even(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    quotient, remainder = divmod(abs(numerator), denominator)
    half = remainder * 2
    if half > denominator or (half == denominator and quotient % 2):
        quotient += 1
    return -quotient if numerator < 0 else quotient


def snap(value: Fraction) -> int:
    return nearest_even(value.numerator, value.denominator)


def clip(value: int) -> int:
    return min(QMAX, max(QMIN, value))


def encoding(value: float, scale: float) -> int:
    return clip(snap(exact_float(value) / exact_float(scale)))


def bias_code(value: float, input_scale: float, weight_scale: float, location: str) -> int:
    ratio = exact_float(value) / (exact_float(input_scale) * exact_float(weight_scale))
    return integer(snap(ratio), location, minimum=BIAS_MIN, maximum=BIAS_MAX)


@dataclass(frozen=True, slots=True)
class Ratio:
    numerator: int
    denominator: int

    def round(self, input_value: int) -> int:
        return nearest_even(self.numerator * input_value, self.denominator)

    @classmethod
    def between(cls, source_scale: float, target_scale: float,
                coefficient_scale: float | None = None) -> Ratio:
        source = exact_float(source_scale)
        if coefficient_scale is not None:
            source *= exact_float(coefficient_scale)
        ratio = source / exact_float(target_scale)
        return cls(ratio.numerator, ratio.denominator)


@dataclass(frozen=True, slots=True)
class AddRatio:
    left: int
    right: int
    denominator: int

    def round(self, a: int, b: int) -> int:
        return nearest_even(self.left * a + self.right * b, self.denominator)

    @classmethod
    def between(cls, a_scale: float, b_scale: float, target_scale: float) -> AddRatio:
        left = Ratio.between(a_scale, target_scale)
        right = Ratio.between(b_scale, target_scale)
        denominator = math.lcm(left.denominator, right.denominator)
        return cls(
            left.numerator * (denominator // left.denominator),
            right.numerator * (denominator // right.denominator),
            denominator,
        )


def add_ratios_per_channel(left_scales: Sequence[float],
                           right_scales: Sequence[float],
                           output_scales: Sequence[float]) -> tuple[AddRatio, ...]:
    """Build one exact combined Add ratio per channel.

    Each channel uses its own two branch scales and its own output scale.
    The construction is the scalar :meth:`AddRatio.between` applied
    independently per channel, so a channel whose three scales equal the
    legacy scalar scales performs the identical single nearest-even round.
    """
    if not (len(left_scales) == len(right_scales) == len(output_scales)):
        fail("scale-count", "add.scales",
             f"per-channel add scale counts disagree: left={len(left_scales)}, "
             f"right={len(right_scales)}, output={len(output_scales)}")
    return tuple(
        AddRatio.between(left, right, output)
        for left, right, output in zip(left_scales, right_scales, output_scales, strict=True)
    )
