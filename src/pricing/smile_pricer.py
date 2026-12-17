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

from src.numeric import (
    require_finite,
    require_int,
    to_float64_array,
    validate_option_type,
    validate_uniform_chain,
)
from src.pricing.black_scholes import NumericLike, bs_price
from src.schemas import OptionLeg, OptionQuote, OptionType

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


def fit_entry_smile(
    entry_chain: Sequence[OptionQuote],
    entry_spot_per_share: float,
    entry_iv30_decimal: float,
) -> SmileModel:
    """Fit a point-in-time quadratic/linear/flat smile and variance split from ``entry_chain``."""
    spot = require_finite(entry_spot_per_share, "entry_spot_per_share", strictly_positive=True)
    iv30 = require_finite(entry_iv30_decimal, "entry_iv30_decimal", strictly_positive=True)
    first = validate_uniform_chain(
        entry_chain, expected_snapshot="entry", caller="fit_entry_smile",
        chain_name="entry_chain", check_expiration=True, check_dte=True, error_style="uniform",
    )
    first_dte = first.dte_calendar

    by_strike: dict[float, list[float]] = {}
    near_atm_half_spreads: list[float] = []
    all_half_spreads: list[float] = []

    for quote in entry_chain:
        if math.isfinite(quote.iv_decimal) and quote.iv_decimal > 0.0:
            by_strike.setdefault(quote.strike_per_share, []).append(quote.iv_decimal)
        mid = quote.mid_per_share
        if math.isfinite(mid) and mid > 0.0:
            rel_hs = (quote.ask_per_share - quote.bid_per_share) / (2.0 * mid)
            all_half_spreads.append(rel_hs)
            if abs(math.log(quote.strike_per_share / spot)) <= NEAR_ATM_LOG_MONEYNESS_BAND:
                near_atm_half_spreads.append(rel_hs)

    unique_strikes = sorted(by_strike.keys())
    n_unique_strikes = len(unique_strikes)
    iv0_entry = float(np.clip(iv30, IV_CLIP_MIN, IV_CLIP_MAX))
    skew_rel_a = 0.0
    curv_rel_b = 0.0
    fit_degree = 0

    if n_unique_strikes >= 1:
        k_arr = np.log(np.asarray(unique_strikes, dtype=np.float64) / spot)
        iv_arr = np.asarray(
            [sum(by_strike[s]) / len(by_strike[s]) for s in unique_strikes],
            dtype=np.float64,
        )
        fitted = False
        for deg in (2, 1):
            if n_unique_strikes < deg + 1:
                continue
            cols = [np.ones_like(k_arr), k_arr] + ([k_arr * k_arr] if deg == 2 else [])
            coeffs, *_ = np.linalg.lstsq(np.column_stack(cols), iv_arr, rcond=None)
            c0 = float(coeffs[0])
            if not all(math.isfinite(float(c)) for c in coeffs) or not (
                IV_CLIP_MIN <= c0 <= IV_CLIP_MAX
            ):
                continue
            cand_skew = float(coeffs[1]) / c0
            cand_curv = float(coeffs[2]) / c0 if deg == 2 else 0.0
            if abs(cand_skew) <= MAX_ABS_SKEW_REL_A and abs(cand_curv) <= MAX_ABS_CURV_REL_B:
                iv0_entry, skew_rel_a, curv_rel_b = c0, cand_skew, cand_curv
                fit_degree = deg
                fitted = True
                break
        if not fitted:
            nearest_k = min(unique_strikes, key=lambda s: (abs(math.log(s / spot)), s))
            iv_nearest = sum(by_strike[nearest_k]) / len(by_strike[nearest_k])
            iv0_entry = float(np.clip(iv_nearest, IV_CLIP_MIN, IV_CLIP_MAX))

    spreads = near_atm_half_spreads or all_half_spreads
    raw_hs = float(np.median(np.asarray(spreads, dtype=np.float64))) if spreads else 0.0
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
        spot, first_dte, iv30, iv0_entry, skew_rel_a, curv_rel_b, fit_degree,
        n_unique_strikes, near_atm_rel_half_spread, implied_diffusive_iv,
        implied_event_var, term_structure_inverted,
    )


def predict_exit_atm_iv(
    model: SmileModel,
    exit_dte_calendar: int,
    *,
    term_structure_crush_ratio: float = 1.0,
) -> float:
    """Predict post-event ATM implied volatility for ``exit_dte_calendar``."""
    exit_dte = require_int(exit_dte_calendar, "exit_dte_calendar", min_value=0)
    crush = require_finite(
        term_structure_crush_ratio, "term_structure_crush_ratio", bounds=(0.0, 1.0)
    )
    if exit_dte == 0:
        return 0.0

    t_exit = exit_dte / 365.0
    v_exit = (1.0 - crush) * model.implied_event_var_decimal + (
        model.implied_diffusive_iv_decimal * model.implied_diffusive_iv_decimal
    ) * t_exit
    return float(np.clip(math.sqrt(max(v_exit, 0.0) / t_exit), IV_CLIP_MIN, IV_CLIP_MAX))


def market_implied_holding_variance(
    smile: SmileModel,
    *,
    entry_dte_calendar: int,
    exit_dte_calendar: int,
    term_structure_crush_ratio: float = 1.0,
    floor: float = 0.0,
) -> float:
    """Compute tower-property holding variance ``max(floor, var_entry - var_exit)``."""
    if entry_dte_calendar <= 0:
        raise ValueError(f"entry_dte_calendar must be > 0, got {entry_dte_calendar}")
    if exit_dte_calendar < 0 or exit_dte_calendar > entry_dte_calendar:
        raise ValueError(
            f"exit_dte_calendar ({exit_dte_calendar}) must be in [0, {entry_dte_calendar}]"
        )
    var_w = (smile.iv0_entry_decimal * smile.iv0_entry_decimal) * (entry_dte_calendar / 365.0)
    if exit_dte_calendar == 0:
        var_exit = 0.0
    else:
        iv_exit = predict_exit_atm_iv(
            smile, exit_dte_calendar, term_structure_crush_ratio=term_structure_crush_ratio
        )
        var_exit = (iv_exit * iv_exit) * (exit_dte_calendar / 365.0)
    return max(floor, var_w - var_exit)


def evaluate_smile_iv(
    iv0_decimal: float,
    skew_rel_a: float,
    curv_rel_b: float,
    strikes: NumericLike,
    spots: NumericLike,
) -> np.ndarray:
    """Evaluate clipped relative smile ``iv0 * (1 + a*k + b*k^2)`` with ``k = ln(K/S)``."""
    iv0 = require_finite(iv0_decimal, "iv0_decimal", strictly_positive=True)
    a = require_finite(skew_rel_a, "skew_rel_a")
    b = require_finite(curv_rel_b, "curv_rel_b")
    k = np.log(
        to_float64_array(strikes, "strikes", strictly_positive=True)
        / to_float64_array(spots, "spots", strictly_positive=True)
    )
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
    opt = validate_option_type(option_type)
    strike = require_finite(strike_per_share, "strike_per_share", strictly_positive=True)
    spots_arr = to_float64_array(exit_spots, "exit_spots", strictly_positive=True)
    if spots_arr.ndim != 1 or spots_arr.size == 0:
        raise ValueError(f"exit_spots must be a non-empty 1-D array, got shape {spots_arr.shape}")
    exit_dte = require_int(exit_dte_calendar, "exit_dte_calendar", min_value=0)
    rate = require_finite(risk_free_rate_decimal, "risk_free_rate_decimal")
    crush = require_finite(
        term_structure_crush_ratio, "term_structure_crush_ratio", bounds=(0.0, 1.0)
    )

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


def price_exit_legs_matrices(
    model: SmileModel,
    legs: Sequence[OptionLeg],
    exit_spots: np.ndarray,
    exit_dte_calendar: int,
    risk_free_rate_decimal: float,
    *,
    term_structure_crush_ratio: float = 1.0,
    quote_cache: dict[tuple[OptionType, float], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build stacked ``(exit_bid_matrix, exit_ask_matrix)`` for ``legs`` over ``exit_spots``."""
    bids_rows: list[np.ndarray] = []
    asks_rows: list[np.ndarray] = []
    for leg in legs:
        key = (leg.option_type, leg.strike_per_share)
        cached = quote_cache.get(key) if quote_cache is not None else None
        if cached is None:
            bid_g, ask_g, _ = price_exit_option_grid(
                model, leg.option_type, leg.strike_per_share, exit_spots, exit_dte_calendar,
                risk_free_rate_decimal, term_structure_crush_ratio=term_structure_crush_ratio,
            )
            if quote_cache is not None:
                quote_cache[key] = (bid_g, ask_g)
        else:
            bid_g, ask_g = cached
        bids_rows.append(bid_g)
        asks_rows.append(ask_g)
    return np.vstack(bids_rows), np.vstack(asks_rows)
