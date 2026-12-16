"""Calendar-free point-in-time volatility stretch and trailing realized volatility.

Zero imports from ``src.sim`` or ``research``. Fits the entry smile strictly from
the point-in-time entry option chain and ``entry_iv30_decimal`` to decompose
weekly variance into priced event variance and diffusive variance. The
dimensionless stretch scalar is

    stretch_rv20 = sqrt(implied_event_var_decimal)
                   / (implied_diffusive_iv_decimal / sqrt(252))

i.e. the priced event move standard deviation in units of one trading day of
diffusive volatility. A structurally neutral earnings jump spans roughly nine
trading days of diffusive variance (about 14% of a quarter's ~63 trading-day
diffusive variance), so the ratio's natural fair anchor is sqrt(9) = 3 daily
diffusive sigmas without importing or hardcoding any DGP parameter.

Trailing ``RV_20`` is also computed with ``dt = 1`` trading-day log returns
(zero holiday heuristics) and retained as a point-in-time diagnostic.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.pricing import chain_atm_straddle_implied_move_decimal, fit_entry_smile
from src.schemas import DailyBar, EventContext

_NO_PAIRED_STRADDLE_MARKER: str = "no strike with both call and put"


@dataclass(frozen=True, slots=True)
class VolStretchEstimate:
    """Point-in-time term-structure volatility stretch and trailing RV summary."""

    valid: bool
    daily_rv_decimal: float | None
    rv20_annualized_decimal: float | None
    rv20_sample_count: int
    implied_move_decimal: float
    weekly_atm_iv_decimal: float
    stretch_rv20: float | None
    skip_reason: str | None


def _validate_window(window: object) -> int:
    if isinstance(window, (bool, np.bool_)) or not isinstance(window, (int, np.integer)):
        raise ValueError(f"window must be a non-boolean integer, got {type(window).__name__}")
    out = int(window)
    if out < 1:
        raise ValueError(f"window must be >= 1, got {out}")
    return out


def compute_trailing_rv20(
    price_history: Sequence[DailyBar],
    *,
    window: int = 20,
) -> tuple[float | None, int]:
    """Compute calendar-free trailing daily RMS log-return volatility over ``window`` returns.

    Uses ``dt = 1`` per consecutive trading bar (no holiday calendar assumptions).
    Returns ``(None, sample_count)`` if fewer than ``window + 1`` bars are available
    or if the resulting daily RV is non-finite or ``<= 0``.
    """
    w = _validate_window(window)
    n_bars = len(price_history)
    if n_bars < w + 1:
        return None, max(0, n_bars - 1)

    trailing_bars = price_history[-(w + 1) :]
    closes = np.asarray([bar.close_per_share for bar in trailing_bars], dtype=np.float64)
    log_rets = np.diff(np.log(closes))
    daily_rv = float(np.sqrt(np.mean(log_rets * log_rets)))
    if not math.isfinite(daily_rv) or daily_rv <= 0.0:
        return None, w
    return daily_rv, w


def compute_vol_stretch(
    ctx: EventContext,
    *,
    window: int = 20,
) -> VolStretchEstimate:
    """Compute point-in-time event/diffusive stretch and trailing ``RV_20`` diagnostics.

    Missing paired call+put strikes on a sparse chain are reported cleanly as
    ``valid=False, skip_reason="no_paired_atm_straddle"``. Chain metadata
    validation errors (non-entry snapshots, mixed dates/tickers, duplicates,
    empty chains) are not swallowed.
    """
    w = _validate_window(window)
    no_paired_atm_straddle = False
    try:
        implied_move_decimal = chain_atm_straddle_implied_move_decimal(
            ctx.entry_chain,
            ctx.entry_spot_per_share,
        )
    except ValueError as exc:
        if _NO_PAIRED_STRADDLE_MARKER not in str(exc):
            raise
        no_paired_atm_straddle = True
        implied_move_decimal = 0.0

    smile = fit_entry_smile(
        ctx.entry_chain,
        ctx.entry_spot_per_share,
        ctx.entry_iv30_decimal,
    )
    weekly_atm_iv_decimal = smile.iv0_entry_decimal

    daily_rv, sample_count = compute_trailing_rv20(ctx.price_history, window=w)
    rv20_ann = daily_rv * math.sqrt(252.0) if daily_rv is not None else None

    if no_paired_atm_straddle:
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=daily_rv,
            rv20_annualized_decimal=rv20_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason="no_paired_atm_straddle",
        )

    if not math.isfinite(implied_move_decimal) or implied_move_decimal <= 0.0:
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=daily_rv,
            rv20_annualized_decimal=rv20_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason="implied_move <= 0",
        )

    if daily_rv is None:
        skip_reason = f"< {w + 1} bars" if len(ctx.price_history) < w + 1 else "daily_rv <= 0"
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=None,
            rv20_annualized_decimal=None,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason=skip_reason,
        )

    if smile.term_structure_inverted:
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=daily_rv,
            rv20_annualized_decimal=rv20_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason="term_structure_inverted",
        )

    if smile.implied_event_var_decimal <= 0.0:
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=daily_rv,
            rv20_annualized_decimal=rv20_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason="implied_event_var <= 0",
        )

    event_sigma_decimal = math.sqrt(smile.implied_event_var_decimal)
    daily_diffusive_sigma_decimal = smile.implied_diffusive_iv_decimal / math.sqrt(252.0)
    if (
        not math.isfinite(daily_diffusive_sigma_decimal)
        or daily_diffusive_sigma_decimal <= 0.0
    ):
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=daily_rv,
            rv20_annualized_decimal=rv20_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move_decimal,
            weekly_atm_iv_decimal=weekly_atm_iv_decimal,
            stretch_rv20=None,
            skip_reason="implied_diffusive_iv <= 0",
        )

    stretch_rv20 = event_sigma_decimal / daily_diffusive_sigma_decimal
    return VolStretchEstimate(
        valid=True,
        daily_rv_decimal=daily_rv,
        rv20_annualized_decimal=rv20_ann,
        rv20_sample_count=sample_count,
        implied_move_decimal=implied_move_decimal,
        weekly_atm_iv_decimal=weekly_atm_iv_decimal,
        stretch_rv20=stretch_rv20,
        skip_reason=None,
    )
