"""Calendar-free point-in-time volatility stretch and trailing realized volatility.

Zero imports from ``src.sim`` or ``research``. Fits the entry smile strictly from
``entry_chain`` and ``entry_iv30_decimal`` to decompose weekly variance into priced
event variance and diffusive variance, producing the dimensionless ratio

    stretch_rv20 = sqrt(implied_event_var_decimal) / (implied_diffusive_iv_decimal / sqrt(252))
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.numeric import require_int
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


def compute_trailing_rv20(
    price_history: Sequence[DailyBar],
    *,
    window: int = 20,
) -> tuple[float | None, int]:
    """Compute calendar-free trailing daily RMS log-return volatility over ``window`` returns."""
    w = require_int(window, "window", min_value=1)
    n_bars = len(price_history)
    if n_bars < w + 1:
        return None, max(0, n_bars - 1)

    closes = np.asarray(
        [bar.close_per_share for bar in price_history[-(w + 1) :]], dtype=np.float64
    )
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
    """Compute point-in-time event/diffusive stretch and trailing ``RV_20`` diagnostics."""
    w = require_int(window, "window", min_value=1)
    no_paired = False
    try:
        implied_move = chain_atm_straddle_implied_move_decimal(
            ctx.entry_chain, ctx.entry_spot_per_share
        )
    except ValueError as exc:
        if _NO_PAIRED_STRADDLE_MARKER not in str(exc):
            raise
        no_paired = True
        implied_move = 0.0

    smile = fit_entry_smile(ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal)
    weekly_atm_iv = smile.iv0_entry_decimal
    daily_rv, sample_count = compute_trailing_rv20(ctx.price_history, window=w)
    rv20_ann = daily_rv * math.sqrt(252.0) if daily_rv is not None else None

    def _skip(
        reason: str,
        *,
        drv: float | None = daily_rv,
        rv_ann: float | None = rv20_ann,
    ) -> VolStretchEstimate:
        return VolStretchEstimate(
            valid=False,
            daily_rv_decimal=drv,
            rv20_annualized_decimal=rv_ann,
            rv20_sample_count=sample_count,
            implied_move_decimal=implied_move,
            weekly_atm_iv_decimal=weekly_atm_iv,
            stretch_rv20=None,
            skip_reason=reason,
        )

    if no_paired:
        return _skip("no_paired_atm_straddle")
    if not math.isfinite(implied_move) or implied_move <= 0.0:
        return _skip("implied_move <= 0")
    if daily_rv is None:
        return _skip(
            f"< {w + 1} bars" if len(ctx.price_history) < w + 1 else "daily_rv <= 0",
            drv=None,
            rv_ann=None,
        )
    if smile.term_structure_inverted:
        return _skip("term_structure_inverted")
    if smile.implied_event_var_decimal <= 0.0:
        return _skip("implied_event_var <= 0")

    daily_diff_sigma = smile.implied_diffusive_iv_decimal / math.sqrt(252.0)
    if not math.isfinite(daily_diff_sigma) or daily_diff_sigma <= 0.0:
        return _skip("implied_diffusive_iv <= 0")

    return VolStretchEstimate(
        valid=True,
        daily_rv_decimal=daily_rv,
        rv20_annualized_decimal=rv20_ann,
        rv20_sample_count=sample_count,
        implied_move_decimal=implied_move,
        weekly_atm_iv_decimal=weekly_atm_iv,
        stretch_rv20=math.sqrt(smile.implied_event_var_decimal) / daily_diff_sigma,
        skip_reason=None,
    )
