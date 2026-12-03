"""Unit conversion and linear calibration propagation."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext


PRECISION = 60
DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Unit:
    dimension: str
    scale: Decimal
    offset: Decimal = Decimal(0)


UNITS = {
    "K": Unit("temperature", Decimal(1)),
    "degC": Unit("temperature", Decimal(1), Decimal("273.15")),
    "m": Unit("length", Decimal(1)),
    "cm": Unit("length", Decimal("0.01")),
    "mm": Unit("length", Decimal("0.001")),
    "um": Unit("length", Decimal("0.000001")),
    "Pa": Unit("pressure", Decimal(1)),
    "kPa": Unit("pressure", Decimal(1000)),
    "bar": Unit("pressure", Decimal(100000)),
}


def number(value):
    if not isinstance(value, str) or len(value) > 40 or not DECIMAL_TEXT.fullmatch(value):
        raise ValueError("quantities must be decimal strings")
    try:
        n = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal string") from exc
    if not n.is_finite() or len(n.as_tuple().digits) > 24 or abs(n.as_tuple().exponent) > 24:
        raise ValueError("decimal is outside supported precision")
    return n


def unit(code):
    if not isinstance(code, str) or code not in UNITS:
        raise ValueError("unsupported unit")
    return UNITS[code]


def absolute(value, code):
    definition = unit(code)
    with localcontext(prec=PRECISION):
        return number(value) * definition.scale + definition.offset


def uncertainty(value, code):
    n = number(value)
    if n < 0:
        raise ValueError("uncertainty must be nonnegative")
    with localcontext(prec=PRECISION):
        return n * unit(code).scale


def coverage_factor(value):
    n = number(value)
    if n <= 0:
        raise ValueError("coverage factor must be positive")
    return n


def is_expanded(row):
    """An expanded statement carries expanded uncertainty plus a positive coverage factor.

    Legacy records carry standard_uncertainty only and keep their original meaning,
    so historical proofs replay identically.
    """
    return "expanded_uncertainty" in row or "coverage_factor" in row


def standard_uncertainty(row, code):
    """Restore the standard uncertainty from one source's own statement.

    An expanded statement is divided by that source's positive coverage factor before
    any scaling or combination. Legacy statements are already standard uncertainties.
    """
    if is_expanded(row):
        factor = coverage_factor(row["coverage_factor"])
        stated = number(row["expanded_uncertainty"])
        if stated < 0:
            raise ValueError("uncertainty must be nonnegative")
        with localcontext(prec=PRECISION):
            return stated * unit(code).scale / factor
    return uncertainty(row["standard_uncertainty"], code)


def uncertainty_basis(row, code):
    """Document how the canonical standard uncertainty was derived."""
    if not is_expanded(row):
        return None
    factor = coverage_factor(row["coverage_factor"])
    stated = number(row["expanded_uncertainty"])
    if stated < 0:
        raise ValueError("uncertainty must be nonnegative")
    definition = unit(code)
    with localcontext(prec=PRECISION):
        canonical_expanded = stated * definition.scale
        canonical_standard = canonical_expanded / factor
    return {
        "stated_uncertainty": row["expanded_uncertainty"],
        "stated_unit": code,
        "coverage_factor": row["coverage_factor"],
        "canonical_expanded_uncertainty": shown(canonical_expanded),
        "canonical_standard_uncertainty": shown(canonical_standard),
        "rule": "expanded_uncertainty_divided_by_coverage_factor",
    }


def shown(value):
    return format(value, "f")


@dataclass(frozen=True)
class Interval:
    low: Decimal
    high: Decimal

    def covers(self, other):
        return self.low <= other.low and other.high <= self.high


def bounds(record, code):
    result = Interval(absolute(record["min"], code), absolute(record["max"], code))
    if result.low > result.high:
        raise ValueError("minimum exceeds maximum")
    return result


@dataclass(frozen=True)
class Signal:
    value: Decimal
    standard: Decimal

    @property
    def envelope(self):
        with localcontext(prec=PRECISION):
            return Interval(self.value - self.standard, self.value + self.standard)

    def evidence(self):
        span = self.envelope
        return {
            "value": shown(self.value),
            "standard_uncertainty": shown(self.standard),
            "min": shown(span.low),
            "max": shown(span.high),
        }


def from_reading(record):
    return Signal(
        absolute(record["value"], record["unit"]),
        standard_uncertainty(record, record["unit"]),
    )


def apply_certificate(signal, certificate):
    """Coefficients are in canonical dimensions, regardless of submitted range units.

    The certificate is its own uncertainty source: an expanded statement is reduced to
    a standard uncertainty with its own coverage factor before the root-sum-of-squares
    combination. All arithmetic keeps full precision; only emitted evidence is rounded.
    """
    with localcontext(prec=PRECISION):
        scale = number(certificate["scale"])
        offset = number(certificate["offset"])
        extra = standard_uncertainty(certificate, certificate["output_unit"])
        combined = ((signal.standard * scale) ** 2 + extra ** 2).sqrt()
        output = Signal(signal.value * scale + offset, combined)
        basis = uncertainty_basis(certificate, certificate["output_unit"])
        if basis is not None:
            basis["combined_standard_uncertainty"] = shown(combined)
            basis["rule"] = "expanded_uncertainty_divided_by_coverage_factor_then_rss"
        return output, basis
