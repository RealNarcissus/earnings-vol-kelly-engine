"""Point-in-time entry smile calibration, variance decomposition, and exit grid pricing.

Zero imports from ``src.sim`` and zero hardcoded DGP smile/spread constants.
Every volatility skew/curvature parameter, near-ATM half-spread, and
weekly-vs-30d diffusive/event variance split is estimated strictly from the
point-in-time entry option chain and entry ``iv30``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.pricing.black_scholes import (
    NumericLike,
    _to_float64_array,
    _validate_option_type,
    _validate_scalar_float,
    bs_price,
)
from src.schemas import OptionQuote, OptionType

IV_CLIP_MIN: float = 0.02
IV_CLIP_MAX: float = 5.0
NEAR_ATM_LOG_MONEYNESS_BAND: float = 0.12
MAX_REL_HALF_SPREAD: float = 0.50
DIFFUSIVE_IV_FLOOR_RATIO: float = 0.15
MAX_ABS_SKEW_REL_A: float = 2.5
MAX_ABS_CURV_REL_B: float = 6.0


@dataclass(frozen=True, slots=True)
class SmileModel:
    """Point-in-time calibrated entry volatility smile and variance decomposition."""

    entry_spot_per_share: float
    entry_dte_calendar: int
    entry_iv30_decimal: float
    iv0_entry_decimal: float
    skew_rel_a: float
    curv_rel_b: float
    fit_degree: int
    n_unique_strikes: int
    near_atm_rel_half_spread: float
    implied_diffusive_iv_decimal: float
    implied_event_var_decimal: float
    term_structure_inverted: bool


def _validate_non_bool_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-boolean integer, got {type(value).__name__}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def fit_entry_smile(
    entry_chain: Sequence[OptionQuote],
    entry_spot_per_share: float,
    entry_iv30_decimal: float,
) -> SmileModel:
    """Fit a point-in-time quadratic/linear/flat smile and variance split from ``entry_chain``.

    Aggregates positive finite ``iv_decimal`` by unique strike before polynomial
    regression so call/put duplicates at the same strike never inflate effective
    degrees of freedom.
    """
    if len(entry_chain) == 0:
        raise ValueError("entry_chain must be non-empty")

    spot = _validate_scalar_float(
        entry_spot_per_share, "entry_spot_per_share", strictly_positive=True
    )
    iv30 = _validate_scalar_float(
        entry_iv30_decimal, "entry_iv30_decimal", strictly_positive=True
    )

    first = entry_chain[0]
    first_ticker = first.ticker
    first_quote_date = first.quote_date
    first_expiration_date = first.expiration_date
    first_dte = first.dte_calendar
    by_strike: dict[float, list[float]] = {}
    near_atm_half_spreads: list[float] = []
    all_half_spreads: list[float] = []

    for quote in entry_chain:
        if quote.snapshot != "entry":
            raise ValueError(
                f"fit_entry_smile requires snapshot == 'entry', got {quote.snapshot!r}"
            )
        if quote.ticker != first_ticker:
            raise ValueError(
                f"fit_entry_smile requires uniform ticker, got {first_ticker!r} and "
                f"{quote.ticker!r}"
            )
        if quote.quote_date != first_quote_date:
            raise ValueError(
                f"fit_entry_smile requires uniform quote_date, got {first_quote_date} and "
                f"{quote.quote_date}"
            )
        if quote.expiration_date != first_expiration_date:
            raise ValueError(
                f"fit_entry_smile requires uniform expiration_date, got {first_expiration_date} "
                f"and {quote.expiration_date}"
            )
        if quote.dte_calendar != first_dte:
            raise ValueError(
                f"fit_entry_smile requires uniform dte_calendar, got {first_dte} and "
                f"{quote.dte_calendar}"
            )
        if math.isfinite(quote.iv_decimal) and quote.iv_decimal > 0.0:
            by_strike.setdefault(quote.strike_per_share, []).append(quote.iv_decimal)

        mid = quote.mid_per_share
        if math.isfinite(mid) and mid > 0.0:
            rel_hs = (quote.ask_per_share - quote.bid_per_share) / (2.0 * mid)
            all_half_spreads.append(rel_hs)
            log_m = abs(math.log(quote.strike_per_share / spot))
            if log_m <= NEAR_ATM_LOG_MONEYNESS_BAND:
                near_atm_half_spreads.append(rel_hs)

    unique_strikes = sorted(by_strike.keys())
    n_unique_strikes = len(unique_strikes)

    iv0_entry: float = float(np.clip(iv30, IV_CLIP_MIN, IV_CLIP_MAX))
    skew_rel_a: float = 0.0
    curv_rel_b: float = 0.0
    fit_degree: int = 0
    fitted = False

    if n_unique_strikes >= 1:
        k_arr = np.log(np.asarray(unique_strikes, dtype=np.float64) / spot)
        iv_arr = np.asarray(
            [sum(by_strike[s]) / len(by_strike[s]) for s in unique_strikes],
            dtype=np.float64,
        )

        if n_unique_strikes >= 3:
            design_q = np.column_stack((np.ones_like(k_arr), k_arr, k_arr * k_arr))
            coeffs_q, *_ = np.linalg.lstsq(design_q, iv_arr, rcond=None)
            c0, c1, c2 = float(coeffs_q[0]), float(coeffs_q[1]), float(coeffs_q[2])
            if (
                all(math.isfinite(c) for c in (c0, c1, c2))
                and IV_CLIP_MIN <= c0 <= IV_CLIP_MAX
            ):
                cand_skew = c1 / c0
                cand_curv = c2 / c0
                if (
                    abs(cand_skew) <= MAX_ABS_SKEW_REL_A
                    and abs(cand_curv) <= MAX_ABS_CURV_REL_B
                ):
                    iv0_entry = c0
                    skew_rel_a = cand_skew
                    curv_rel_b = cand_curv
                    fit_degree = 2
                    fitted = True

        if not fitted and n_unique_strikes >= 2:
            design_l = np.column_stack((np.ones_like(k_arr), k_arr))
            coeffs_l, *_ = np.linalg.lstsq(design_l, iv_arr, rcond=None)
            c0, c1 = float(coeffs_l[0]), float(coeffs_l[1])
            if all(math.isfinite(c) for c in (c0, c1)) and IV_CLIP_MIN <= c0 <= IV_CLIP_MAX:
                cand_skew = c1 / c0
                if abs(cand_skew) <= MAX_ABS_SKEW_REL_A:
                    iv0_entry = c0
                    skew_rel_a = cand_skew
                    curv_rel_b = 0.0
                    fit_degree = 1
                    fitted = True

        if not fitted:
            nearest_strike = min(
                unique_strikes, key=lambda s: (abs(math.log(s / spot)), s)
            )
            iv_nearest = sum(by_strike[nearest_strike]) / len(by_strike[nearest_strike])
            iv0_entry = float(np.clip(iv_nearest, IV_CLIP_MIN, IV_CLIP_MAX))
            skew_rel_a = 0.0
            curv_rel_b = 0.0
            fit_degree = 0

    if near_atm_half_spreads:
        raw_hs = float(np.median(np.asarray(near_atm_half_spreads, dtype=np.float64)))
    elif all_half_spreads:
        raw_hs = float(np.median(np.asarray(all_half_spreads, dtype=np.float64)))
    else:
        raw_hs = 0.0
    near_atm_rel_half_spread = float(np.clip(raw_hs, 0.0, MAX_REL_HALF_SPREAD))

    t_w = first_dte / 365.0
    t_30 = 30.0 / 365.0
    var_w = (iv0_entry * iv0_entry) * t_w
    var_30 = (iv30 * iv30) * t_30

    if first_dte <= 0 or first_dte >= 30 or var_30 <= var_w:
        term_structure_inverted = True
        implied_diffusive_iv = float(np.clip(min(iv30, iv0_entry), IV_CLIP_MIN, IV_CLIP_MAX))
        implied_event_var = 0.0
    else:
        raw_diff = math.sqrt((var_30 - var_w) / (t_30 - t_w))
        capped_diff = min(iv0_entry, max(raw_diff, DIFFUSIVE_IV_FLOOR_RATIO * iv30))
        implied_diffusive_iv = float(np.clip(capped_diff, IV_CLIP_MIN, IV_CLIP_MAX))
        implied_event_var = max(0.0, var_w - (implied_diffusive_iv * implied_diffusive_iv) * t_w)
        term_structure_inverted = False

    return SmileModel(
        entry_spot_per_share=spot,
        entry_dte_calendar=first_dte,
        entry_iv30_decimal=iv30,
        iv0_entry_decimal=iv0_entry,
        skew_rel_a=skew_rel_a,
        curv_rel_b=curv_rel_b,
        fit_degree=fit_degree,
        n_unique_strikes=n_unique_strikes,
        near_atm_rel_half_spread=near_atm_rel_half_spread,
        implied_diffusive_iv_decimal=implied_diffusive_iv,
        implied_event_var_decimal=implied_event_var,
        term_structure_inverted=term_structure_inverted,
    )


def predict_exit_atm_iv(
    model: SmileModel,
    exit_dte_calendar: int,
    *,
    term_structure_crush_ratio: float = 1.0,
) -> float:
    """Predict post-event ATM implied volatility for ``exit_dte_calendar``."""
    exit_dte = _validate_non_bool_non_negative_int(exit_dte_calendar, "exit_dte_calendar")
    crush = _validate_scalar_float(term_structure_crush_ratio, "term_structure_crush_ratio")
    if not (0.0 <= crush <= 1.0):
        raise ValueError(f"term_structure_crush_ratio must be in [0, 1], got {crush!r}")

    if exit_dte == 0:
        return 0.0

    t_exit = exit_dte / 365.0
    v_exit = (1.0 - crush) * model.implied_event_var_decimal + (
        model.implied_diffusive_iv_decimal * model.implied_diffusive_iv_decimal
    ) * t_exit
    return float(np.clip(math.sqrt(max(v_exit, 0.0) / t_exit), IV_CLIP_MIN, IV_CLIP_MAX))


def evaluate_smile_iv(
    iv0_decimal: float,
    skew_rel_a: float,
    curv_rel_b: float,
    strikes: NumericLike,
    spots: NumericLike,
) -> np.ndarray:
    """Evaluate clipped relative smile ``iv0 * (1 + a*k + b*k^2)`` with ``k = ln(K/S)``."""
    iv0 = _validate_scalar_float(iv0_decimal, "iv0_decimal", strictly_positive=True)
    a = _validate_scalar_float(skew_rel_a, "skew_rel_a")
    b = _validate_scalar_float(curv_rel_b, "curv_rel_b")
    strikes_arr = _to_float64_array(strikes, "strikes", strictly_positive=True)
    spots_arr = _to_float64_array(spots, "spots", strictly_positive=True)
    k = np.log(strikes_arr / spots_arr)
    iv = iv0 * (1.0 + a * k + b * k * k)
    return np.asarray(np.clip(iv, IV_CLIP_MIN, IV_CLIP_MAX), dtype=np.float64)


def price_exit_option_grid(
    model: SmileModel,
    option_type: OptionType,
    strike_per_share: float,
    exit_spots: np.ndarray,
    exit_dte_calendar: int,
    risk_free_rate_decimal: float,
    *,
    term_structure_crush_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(exit_bid_grid, exit_ask_grid, exit_mid_grid)`` across a 1-D spot grid."""
    opt = _validate_option_type(option_type)
    strike = _validate_scalar_float(strike_per_share, "strike_per_share", strictly_positive=True)
    spots_arr = _to_float64_array(exit_spots, "exit_spots", strictly_positive=True)
    if spots_arr.ndim != 1 or spots_arr.size == 0:
        raise ValueError(
            f"exit_spots must be a non-empty 1-D array, got shape {spots_arr.shape}"
        )
    exit_dte = _validate_non_bool_non_negative_int(exit_dte_calendar, "exit_dte_calendar")
    rate = _validate_scalar_float(risk_free_rate_decimal, "risk_free_rate_decimal")
    crush = _validate_scalar_float(term_structure_crush_ratio, "term_structure_crush_ratio")
    if not (0.0 <= crush <= 1.0):
        raise ValueError(f"term_structure_crush_ratio must be in [0, 1], got {crush!r}")

    if exit_dte == 0:
        intrinsic = bs_price(spots_arr, strike, 0.0, rate, 0.0, opt)
        return intrinsic.copy(), intrinsic.copy(), intrinsic

    iv0_exit = predict_exit_atm_iv(model, exit_dte, term_structure_crush_ratio=crush)
    iv_grid = evaluate_smile_iv(iv0_exit, model.skew_rel_a, model.curv_rel_b, strike, spots_arr)
    mid = bs_price(spots_arr, strike, exit_dte / 365.0, rate, iv_grid, opt)
    half_spread = mid * model.near_atm_rel_half_spread
    bid = np.asarray(np.maximum(0.0, mid - half_spread), dtype=np.float64)
    ask = np.asarray(mid + half_spread, dtype=np.float64)
    return bid, ask, mid
