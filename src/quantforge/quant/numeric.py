
"""Symmetric v1 scales, exact binary64 ratios and integer rounding."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from ..graph.contracts import fail, finite, integer

QMIN = -127
QMAX = 127
BIAS_MIN = -(1 << 63)
BIAS_MAX = (1 << 63) - 1
SCHEME = "symmetric-int8"
ROUNDING = "nearest-even"

# Classes of the exact pre-rounding rational value.  The classification is
# always made from the same integer numerator/denominator pair that feeds
# nearest-even rounding, never from the rounded code or a float approximation.
ROUND_EXACT = "exact"
ROUND_TIE_POSITIVE = "tie_positive"
ROUND_TIE_NEGATIVE = "tie_negative"
ROUND_FRACTIONAL = "fractional"
ROUNDING_CLASSES = (ROUND_EXACT, ROUND_TIE_POSITIVE, ROUND_TIE_NEGATIVE, ROUND_FRACTIONAL)


def classify_rounding(numerator: int, denominator: int) -> str:
    """Classify an exact ratio before nearest-even rounding.

    ``exact`` means the ratio is an integer (the division is exact);
    ``tie_positive``/``tie_negative`` mean the fractional part is exactly
    one half with the matching sign; ``fractional`` is every other
    non-integer ratio.  ``denominator`` must be positive.
    """
    if type(numerator) is not int or type(denominator) is not int:
        raise ValueError("rounding classification requires integer numerator and denominator")
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    if numerator % denominator == 0:
        return ROUND_EXACT
    remainder = abs(numerator) % denominator
    if remainder * 2 == denominator:
        return ROUND_TIE_POSITIVE if numerator > 0 else ROUND_TIE_NEGATIVE
    return ROUND_FRACTIONAL


def classify_fraction(value: Fraction) -> str:
    return classify_rounding(value.numerator, value.denominator)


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
