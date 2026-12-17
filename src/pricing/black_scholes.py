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


def _contains_bool(value: object) -> bool:
    """Return True if ``value`` is or contains any ``bool`` or ``np.bool_``."""
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype == object:
            return any(_contains_bool(item) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(item) for item in value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return any(_contains_bool(item) for item in value)
    return False


def _to_float64_array(value: object, name: str, *, strictly_positive: bool = False) -> np.ndarray:
    """Convert scalar or array-like input to a validated finite ``float64`` array."""
    if isinstance(value, (str, bytes, bytearray)) or _contains_bool(value):
        raise ValueError(f"{name} must be numeric and must not contain booleans")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} could not be converted to float64 array") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be strictly positive (> 0)")
    return arr


def _validate_option_type(option_type: object) -> OptionType:
    if option_type == "call":
        return "call"
    if option_type == "put":
        return "put"
    raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")


def _validate_scalar_float(
    value: object,
    name: str,
    *,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a real number") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {out!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    return out


def _prepare_bs_inputs(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, OptionType]:
    opt = _validate_option_type(option_type)
    spot_arr = _to_float64_array(spot, "spot", strictly_positive=True)
    strike_arr = _to_float64_array(strike, "strike", strictly_positive=True)
    t_arr = _to_float64_array(t_years, "t_years")
    rate_arr = _to_float64_array(rate, "rate")
    sigma_arr = _to_float64_array(sigma, "sigma")
    s_b, k_b, t_b, r_b, sig_b = np.broadcast_arrays(
        spot_arr, strike_arr, t_arr, rate_arr, sigma_arr
    )
    t_nonneg = np.where(t_b > 0.0, t_b, 0.0)
    r_eff = np.where(t_b > 0.0, r_b, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        disc_exp = -r_eff * t_nonneg
    if not np.all(np.isfinite(disc_exp)) or np.any(disc_exp > 700.0):
        raise ValueError(
            "rate * max(t_years, 0) causes discount-factor overflow "
            "(-rate * max(t_years, 0) must be finite and <= 700)"
        )
    with np.errstate(over="ignore", under="ignore"):
        k_pv_check = k_b * np.exp(np.clip(disc_exp, -745.0, 700.0))
    if not np.all(np.isfinite(k_pv_check)):
        raise ValueError("strike * exp(-rate * max(t_years, 0)) overflows float64")
    return s_b, k_b, t_b, r_b, sig_b, opt


def bs_price(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
) -> np.ndarray:
    """Compute vectorized Black-Scholes European option prices per share.

    Exact boundary behavior with zero ``RuntimeWarning``:
    - ``t_years <= 0``: undiscounted intrinsic value.
    - ``t_years > 0`` and ``sigma <= 0``: discounted intrinsic value preserving
      exact put-call parity ``C - P = S - K * exp(-r * max(T, 0))``.
    """
    s_arr, k_arr, t_arr, r_arr, sig_arr, opt = _prepare_bs_inputs(
        spot, strike, t_years, rate, sigma, option_type
    )

    pos_ts = (t_arr > 0.0) & (sig_arr > 0.0)
    raw_vol_sqrt_t = np.where(
        pos_ts,
        np.where(pos_ts, sig_arr, 0.0) * np.sqrt(np.where(pos_ts, t_arr, 0.0)),
        0.0,
    )
    live = pos_ts & np.isfinite(raw_vol_sqrt_t) & (raw_vol_sqrt_t > _MIN_LIVE_VOL_SQRT_T)

    safe_t = np.where(live, t_arr, 1.0)
    safe_r = np.where(live, r_arr, 0.0)
    vol_sqrt_t = np.where(live, raw_vol_sqrt_t, 1.0)
    disc_live = np.exp(np.clip(-safe_r * safe_t, -745.0, 700.0))

    d1 = (np.log(s_arr) - np.log(k_arr) + safe_r * safe_t) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    t_nonneg = np.where(t_arr > 0.0, t_arr, 0.0)
    r_nonneg_t = np.where(t_arr > 0.0, r_arr, 0.0)
    k_pv = k_arr * np.exp(np.clip(-r_nonneg_t * t_nonneg, -745.0, 700.0))

    if opt == "call":
        live_price = s_arr * ndtr(d1) - k_arr * disc_live * ndtr(d2)
        non_live_price = np.maximum(s_arr - k_pv, 0.0)
    else:
        live_price = k_arr * disc_live * ndtr(-d2) - s_arr * ndtr(-d1)
        non_live_price = np.maximum(k_pv - s_arr, 0.0)

    price = np.where(live, np.maximum(live_price, 0.0), non_live_price)
    return np.asarray(price, dtype=np.float64)


def bs_greeks(
    spot: NumericLike,
    strike: NumericLike,
    t_years: NumericLike,
    rate: NumericLike,
    sigma: NumericLike,
    option_type: OptionType,
) -> BSGreeks:
    """Compute vectorized Black-Scholes price, delta, gamma, vega, and theta_per_year.

    ``vega`` is per 1.00 decimal implied volatility; ``theta_per_year`` is
    annualized ``dV/dt = -dV/dT``. Boundary states (``T <= 0`` or ``sigma <= 0``)
    yield exact intrinsic prices, step-function deltas (0.5 at ``S == K_pv``),
    and identically zero gamma, vega, and theta with zero ``RuntimeWarning``.
    """
    s_arr, k_arr, t_arr, r_arr, sig_arr, opt = _prepare_bs_inputs(
        spot, strike, t_years, rate, sigma, option_type
    )

    pos_ts = (t_arr > 0.0) & (sig_arr > 0.0)
    raw_vol_sqrt_t = np.where(
        pos_ts,
        np.where(pos_ts, sig_arr, 0.0) * np.sqrt(np.where(pos_ts, t_arr, 0.0)),
        0.0,
    )
    live = pos_ts & np.isfinite(raw_vol_sqrt_t) & (raw_vol_sqrt_t > _MIN_LIVE_VOL_SQRT_T)

    safe_t = np.where(live, t_arr, 1.0)
    safe_sigma = np.where(live, sig_arr, 1.0)
    safe_r = np.where(live, r_arr, 0.0)
    sqrt_t = np.sqrt(safe_t)
    vol_sqrt_t = np.where(live, raw_vol_sqrt_t, 1.0)
    disc_live = np.exp(np.clip(-safe_r * safe_t, -745.0, 700.0))

    d1 = (np.log(s_arr) - np.log(k_arr) + safe_r * safe_t) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t

    d1_clipped = np.clip(d1, -_PDF_D1_CLIP, _PDF_D1_CLIP)
    pdf_d1 = np.where(
        np.abs(d1) <= _PDF_D1_CLIP,
        np.exp(-0.5 * d1_clipped * d1_clipped) * _INV_SQRT_2PI,
        0.0,
    )

    t_nonneg = np.where(t_arr > 0.0, t_arr, 0.0)
    r_nonneg_t = np.where(t_arr > 0.0, r_arr, 0.0)
    k_pv = k_arr * np.exp(np.clip(-r_nonneg_t * t_nonneg, -745.0, 700.0))
    non_live_delta_call = np.where(s_arr > k_pv, 1.0, np.where(s_arr < k_pv, 0.0, 0.5))

    ndtr_d1 = ndtr(d1)
    if opt == "call":
        ndtr_d2 = ndtr(d2)
        live_price = s_arr * ndtr_d1 - k_arr * disc_live * ndtr_d2
        non_live_price = np.maximum(s_arr - k_pv, 0.0)
        delta = np.where(live, ndtr_d1, non_live_delta_call)
        theta_live = -(s_arr * pdf_d1 * safe_sigma) / (2.0 * sqrt_t) - (
            safe_r * k_arr * disc_live * ndtr_d2
        )
    else:
        ndtr_neg_d2 = ndtr(-d2)
        live_price = k_arr * disc_live * ndtr_neg_d2 - s_arr * ndtr(-d1)
        non_live_price = np.maximum(k_pv - s_arr, 0.0)
        delta = np.where(live, ndtr_d1 - 1.0, non_live_delta_call - 1.0)
        theta_live = -(s_arr * pdf_d1 * safe_sigma) / (2.0 * sqrt_t) + (
            safe_r * k_arr * disc_live * ndtr_neg_d2
        )

    price = np.where(live, np.maximum(live_price, 0.0), non_live_price)
    with np.errstate(under="ignore"):
        s_vol_sqrt_t = s_arr * vol_sqrt_t
    gamma_live = live & (s_vol_sqrt_t > 1e-300) & np.isfinite(s_vol_sqrt_t)
    safe_gamma_den = np.where(gamma_live, s_vol_sqrt_t, 1.0)
    gamma = np.where(gamma_live, pdf_d1 / safe_gamma_den, 0.0)
    vega = np.where(live, s_arr * pdf_d1 * sqrt_t, 0.0)
    theta_per_year = np.where(live, theta_live, 0.0)

    return BSGreeks(
        price=np.asarray(price, dtype=np.float64),
        delta=np.asarray(delta, dtype=np.float64),
        gamma=np.asarray(gamma, dtype=np.float64),
        vega=np.asarray(vega, dtype=np.float64),
        theta_per_year=np.asarray(theta_per_year, dtype=np.float64),
    )


def chain_atm_straddle_implied_move_decimal(
    entry_chain: Sequence[OptionQuote],
    spot_per_share: float,
) -> float:
    """Compute ATM straddle implied move ``(call_mid + put_mid) / spot_per_share``.

    Selects the strike having both ``"call"`` and ``"put"`` quotes that minimizes
    ``abs(strike - spot_per_share)``, with deterministic lower-strike tie-breaking.
    """
    spot = _validate_scalar_float(spot_per_share, "spot_per_share", strictly_positive=True)
    if len(entry_chain) == 0:
        raise ValueError("entry_chain must be non-empty")

    first = entry_chain[0]
    calls_by_strike: dict[float, OptionQuote] = {}
    puts_by_strike: dict[float, OptionQuote] = {}
    for quote in entry_chain:
        if quote.snapshot != "entry":
            raise ValueError(
                f"chain_atm_straddle_implied_move_decimal requires snapshot == 'entry', "
                f"got {quote.snapshot!r}"
            )
        if quote.ticker != first.ticker:
            raise ValueError(
                f"Mixed ticker in entry_chain: {first.ticker!r} and {quote.ticker!r}"
            )
        if quote.quote_date != first.quote_date:
            raise ValueError(
                f"Mixed quote_date in entry_chain: {first.quote_date} and {quote.quote_date}"
            )
        if quote.expiration_date != first.expiration_date:
            raise ValueError(
                f"Mixed expiration_date in entry_chain: {first.expiration_date} and "
                f"{quote.expiration_date}"
            )
        if quote.option_type == "call":
            if quote.strike_per_share in calls_by_strike:
                raise ValueError(
                    f"Duplicate ('call', {quote.strike_per_share}) quote in entry_chain"
                )
            calls_by_strike[quote.strike_per_share] = quote
        elif quote.option_type == "put":
            if quote.strike_per_share in puts_by_strike:
                raise ValueError(
                    f"Duplicate ('put', {quote.strike_per_share}) quote in entry_chain"
                )
            puts_by_strike[quote.strike_per_share] = quote
        else:
            raise ValueError(f"Unsupported option_type {quote.option_type!r}")

    paired_strikes = calls_by_strike.keys() & puts_by_strike.keys()
    if not paired_strikes:
        raise ValueError("entry_chain has no strike with both call and put quotes")

    atm_strike = min(paired_strikes, key=lambda k: (abs(k - spot), k))
    straddle_mid = (
        calls_by_strike[atm_strike].mid_per_share + puts_by_strike[atm_strike].mid_per_share
    )
    return straddle_mid / spot


def sigma_t_move_decimal(iv_decimal: float, t_years: float) -> float:
    """Compute one-sigma diffusive move ``iv_decimal * sqrt(max(t_years, 0))``."""
    iv = _validate_scalar_float(iv_decimal, "iv_decimal", non_negative=True)
    t = _validate_scalar_float(t_years, "t_years")
    return iv * math.sqrt(max(t, 0.0))
