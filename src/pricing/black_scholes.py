"""Vectorized Black-Scholes option pricing, Greeks, and implied-move helpers.

Zero imports from ``src.sim``. All inputs are strictly validated against
booleans, non-finite values, and invalid option domains, with exact
warning-free handling at the ``T <= 0`` and ``sigma <= 0`` boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from src.numeric import (
    require_finite,
    to_float64_array,
    validate_option_type,
    validate_uniform_chain,
)
from src.schemas import OptionQuote, OptionType

_INV_SQRT_2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_PDF_D1_CLIP: float = 40.0
_MIN_LIVE_VOL_SQRT_T: float = 1e-150

NumericLike = float | int | np.floating | np.integer | np.ndarray | Sequence[float]


@dataclass(frozen=True, slots=True)
class BSGreeks:
    """Vectorized Black-Scholes option price and first/second-order Greeks."""

    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta_per_year: np.ndarray


def _bs_core(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
    *,
    with_greeks: bool,
) -> tuple[np.ndarray, BSGreeks | None]:
    opt = validate_option_type(option_type)
    s_arr, k_arr, t_arr, r_arr, sig_arr = np.broadcast_arrays(
        to_float64_array(spot, "spot", strictly_positive=True),
        to_float64_array(strike, "strike", strictly_positive=True),
        to_float64_array(t_years, "t_years"),
        to_float64_array(rate, "rate"),
        to_float64_array(sigma, "sigma"),
    )
    t_nonneg = np.where(t_arr > 0.0, t_arr, 0.0)
    r_nonneg_t = np.where(t_arr > 0.0, r_arr, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        disc_exp = -r_nonneg_t * t_nonneg
    if not np.all(np.isfinite(disc_exp)) or np.any(disc_exp > 700.0):
        raise ValueError(
            "rate * max(t_years, 0) causes discount-factor overflow "
            "(-rate * max(t_years, 0) must be finite and <= 700)"
        )
    with np.errstate(over="ignore", under="ignore"):
        k_pv = k_arr * np.exp(np.clip(disc_exp, -745.0, 700.0))
    if not np.all(np.isfinite(k_pv)):
        raise ValueError("strike * exp(-rate * max(t_years, 0)) overflows float64")

    pos_ts = (t_arr > 0.0) & (sig_arr > 0.0)
    with np.errstate(over="ignore", under="ignore"):
        raw_vol_sqrt_t = np.where(pos_ts, sig_arr, 0.0) * np.sqrt(np.where(pos_ts, t_arr, 0.0))
    inf_vol = pos_ts & np.isposinf(raw_vol_sqrt_t)
    live = pos_ts & np.isfinite(raw_vol_sqrt_t) & (raw_vol_sqrt_t > _MIN_LIVE_VOL_SQRT_T)

    safe_t = np.where(live, t_arr, 1.0)
    safe_sigma = np.where(live, sig_arr, 1.0)
    safe_r = np.where(live, r_arr, 0.0)
    vol_sqrt_t = np.where(live, raw_vol_sqrt_t, 1.0)
    disc_live = np.exp(np.clip(-safe_r * safe_t, -745.0, 700.0))

    d1 = (np.log(s_arr) - np.log(k_arr) + safe_r * safe_t) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    ndtr_d1 = ndtr(d1)
    if opt == "call":
        ndtr_d2_signed = ndtr(d2)
        live_price = s_arr * ndtr_d1 - k_arr * disc_live * ndtr_d2_signed
        non_live_price = np.where(inf_vol, s_arr, np.maximum(s_arr - k_pv, 0.0))
    else:
        ndtr_d2_signed = ndtr(-d2)
        live_price = k_arr * disc_live * ndtr_d2_signed - s_arr * ndtr(-d1)
        non_live_price = np.where(inf_vol, k_pv, np.maximum(k_pv - s_arr, 0.0))

    price = np.asarray(
        np.where(live, np.maximum(live_price, 0.0), non_live_price), dtype=np.float64
    )
    if not with_greeks:
        return price, None

    non_live_delta_call = np.where(inf_vol | (s_arr > k_pv), 1.0, np.where(s_arr < k_pv, 0.0, 0.5))
    d1_clipped = np.clip(d1, -_PDF_D1_CLIP, _PDF_D1_CLIP)
    pdf_d1 = np.where(
        np.abs(d1) <= _PDF_D1_CLIP,
        np.exp(-0.5 * d1_clipped * d1_clipped) * _INV_SQRT_2PI,
        0.0,
    )
    sqrt_t = np.sqrt(safe_t)
    theta_decay = -(s_arr * pdf_d1 * safe_sigma) / (2.0 * sqrt_t)
    rate_term = safe_r * k_arr * disc_live * ndtr_d2_signed

    if opt == "call":
        delta = np.where(live, ndtr_d1, non_live_delta_call)
        theta_live = theta_decay - rate_term
    else:
        delta = np.where(live, ndtr_d1 - 1.0, non_live_delta_call - 1.0)
        theta_live = theta_decay + rate_term

    with np.errstate(over="ignore", under="ignore"):
        s_vol_sqrt_t = s_arr * vol_sqrt_t
        rk_pv = r_nonneg_t * k_pv
    gamma_live = live & (s_vol_sqrt_t > 1e-300) & np.isfinite(s_vol_sqrt_t)
    safe_gamma_den = np.where(gamma_live, s_vol_sqrt_t, 1.0)
    theta_non = 0.0 if opt == "call" else np.where(inf_vol & np.isfinite(rk_pv), rk_pv, 0.0)

    return price, BSGreeks(
        price=price,
        delta=np.asarray(delta, dtype=np.float64),
        gamma=np.asarray(np.where(gamma_live, pdf_d1 / safe_gamma_den, 0.0), dtype=np.float64),
        vega=np.asarray(np.where(live, s_arr * pdf_d1 * sqrt_t, 0.0), dtype=np.float64),
        theta_per_year=np.asarray(np.where(live, theta_live, theta_non), dtype=np.float64),
    )


def bs_price(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
) -> np.ndarray:
    """Compute vectorized Black-Scholes European option prices per share."""
    return _bs_core(spot, strike, t_years, rate, sigma, option_type, with_greeks=False)[0]


def bs_greeks(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
) -> BSGreeks:
    """Compute vectorized Black-Scholes price, delta, gamma, vega, and theta_per_year."""
    greeks = _bs_core(spot, strike, t_years, rate, sigma, option_type, with_greeks=True)[1]
    assert greeks is not None
    return greeks


def chain_atm_straddle_implied_move_decimal(
    entry_chain: Sequence[OptionQuote],
    spot_per_share: float,
) -> float:
    """Compute ATM straddle implied move ``(call_mid + put_mid) / spot_per_share``."""
    spot = require_finite(spot_per_share, "spot_per_share", strictly_positive=True)
    validate_uniform_chain(
        entry_chain,
        expected_snapshot="entry",
        caller="chain_atm_straddle_implied_move_decimal",
        chain_name="entry_chain",
        error_style="mixed",
    )

    calls_by_strike: dict[float, OptionQuote] = {}
    puts_by_strike: dict[float, OptionQuote] = {}
    for quote in entry_chain:
        q_opt = validate_option_type(quote.option_type)
        target = calls_by_strike if q_opt == "call" else puts_by_strike
        if quote.strike_per_share in target:
            raise ValueError(
                f"Duplicate ({q_opt!r}, {quote.strike_per_share}) quote in entry_chain"
            )
        target[quote.strike_per_share] = quote

    paired_strikes = calls_by_strike.keys() & puts_by_strike.keys()
    if not paired_strikes:
        raise ValueError("entry_chain has no strike with both call and put quotes")

    atm_strike = min(paired_strikes, key=lambda k: (abs(k - spot), k))
    straddle_mid = (
        calls_by_strike[atm_strike].mid_per_share + puts_by_strike[atm_strike].mid_per_share
    )
    return straddle_mid / spot


def build_strike_grid(spot: float) -> list[float]:
    """Build symmetric 19-strike ladder around ``spot`` using standard option tick steps."""
    step = next((s for th, s in ((200.0, 5.0), (50.0, 2.5), (20.0, 1.0)) if spot >= th), 0.5)
    center = round(spot / step) * step
    return [k for offset in range(-9, 10) if (k := round(center + offset * step, 4)) > 0.0]


def sigma_t_move_decimal(iv_decimal: float, t_years: float) -> float:
    """Compute one-sigma diffusive move ``iv_decimal * sqrt(max(t_years, 0))``."""
    iv = require_finite(iv_decimal, "iv_decimal", non_negative=True)
    t = require_finite(t_years, "t_years")
    return iv * math.sqrt(max(t, 0.0))
