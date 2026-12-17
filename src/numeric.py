"""Shared numeric validation, option-chain uniformity checks, and math helpers.

Zero imports from ``src.sim``, ``research``, or network modules. Shared by
``src.pricing``, ``src.risk``, ``src.models``, ``src.strategy``, and ``research``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, cast

import numpy as np

from src.schemas import OptionQuote, OptionType, SnapshotKind


def contains_bool(value: object) -> bool:
    """Return True if ``value`` is or contains any ``bool`` or ``np.bool_``."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        arr = cast(np.ndarray[Any, Any], value)
        if arr.dtype == np.bool_:
            return True
        if arr.dtype == object:
            return any(contains_bool(item) for item in arr.flat)
        return False
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        seq = cast(Sequence[object], value)
        return any(contains_bool(item) for item in seq)
    return False


def require_finite(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
    bounds: tuple[float, float] | None = None,
) -> float:
    """Validate and coerce a real non-boolean scalar to a finite ``float``."""
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {out!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    if bounds is not None and not (bounds[0] <= out <= bounds[1]):
        raise ValueError(f"{name} must be in [{bounds[0]}, {bounds[1]}], got {out!r}")
    return out


def require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    non_zero: bool = False,
    max_abs: int | None = None,
) -> int:
    """Validate a non-boolean integer scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {type(value).__name__}")
    out = int(cast(int, value))
    if non_zero and out == 0:
        raise ValueError(f"{name} must be non-zero")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_abs is not None and abs(out) > max_abs:
        raise ValueError(f"{name} ({out}) exceeds overflow guard (|value| <= {max_abs})")
    return out


def to_float64_array(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> np.ndarray:
    """Convert numeric scalar or array-like input to a validated finite ``float64`` array."""
    if isinstance(value, (str, bytes, bytearray)) or contains_bool(value):
        raise ValueError(f"{name} must be numeric and must not contain booleans")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to float64 array") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive (> 0)")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be >= 0")
    return arr


def validate_option_type(option_type: object) -> OptionType:
    """Validate and narrow ``option_type`` to ``'call'`` or ``'put'``."""
    if option_type == "call":
        return "call"
    if option_type == "put":
        return "put"
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def student_t_scale_correction(df: float) -> float:
    """Return ``sqrt((df - 2) / df)`` so Student-t draws match variance ``1.0``."""
    return math.sqrt((df - 2.0) / df) if df > 2.0 else 1.0


def validate_uniform_chain(
    chain: Sequence[OptionQuote],
    *,
    expected_snapshot: SnapshotKind,
    caller: str,
    chain_name: str = "entry_chain",
    check_expiration: bool = True,
    check_dte: bool = False,
    error_style: Literal["uniform", "mixed"] = "uniform",
) -> OptionQuote:
    """Validate non-empty snapshot, ticker, quote_date, and optional expiration/DTE uniformity."""
    if len(chain) == 0:
        raise ValueError(f"{chain_name} must be non-empty")

    first = chain[0]
    for quote in chain:
        if quote.snapshot != expected_snapshot:
            raise ValueError(
                f"{caller} requires snapshot == {expected_snapshot!r}, got {quote.snapshot!r}"
            )
        checks: list[tuple[str, object, object]] = [
            ("ticker", first.ticker, quote.ticker),
            ("quote_date", first.quote_date, quote.quote_date),
        ]
        if check_expiration:
            checks.append(("expiration_date", first.expiration_date, quote.expiration_date))
        if check_dte:
            checks.append(("dte_calendar", first.dte_calendar, quote.dte_calendar))
        for field_name, v0, val in checks:
            if val != v0:
                if error_style == "mixed":
                    raise ValueError(f"Mixed {field_name} in {chain_name}: {v0!r} and {val!r}")
                raise ValueError(f"{caller} requires uniform {field_name}, got {v0!r} and {val!r}")
    return first
