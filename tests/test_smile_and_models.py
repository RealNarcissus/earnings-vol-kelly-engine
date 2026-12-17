"""Offline tests for Black-Scholes pricing, PIT smile calibration, and AST isolation."""

from __future__ import annotations

import ast
import math
import warnings
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.data.forensics_loader import to_option_quotes
from src.pricing import (
    IV_CLIP_MAX,
    IV_CLIP_MIN,
    MAX_REL_HALF_SPREAD,
    bs_greeks,
    bs_price,
    chain_atm_straddle_implied_move_decimal,
    evaluate_smile_iv,
    fit_entry_smile,
    predict_exit_atm_iv,
    price_exit_option_grid,
    sigma_t_move_decimal,
)
from src.schemas import OptionQuote, OptionType
from src.sim.market_generator import GeneratorConfig, generate_market


def _make_quote(
    *,
    strike: float,
    option_type: OptionType,
    bid: float,
    ask: float,
    iv: float,
    spot: float = 100.0,
    dte: int = 4,
    snapshot: str = "entry",
) -> OptionQuote:
    q_date = date(2025, 1, 6)
    exp_date = q_date + timedelta(days=dte)
    return OptionQuote(
        ticker="TEST",
        quote_date=q_date,
        expiration_date=exp_date,
        snapshot="entry" if snapshot == "entry" else "exit",
        option_type=option_type,
        strike_per_share=strike,
        bid_per_share=bid,
        ask_per_share=ask,
        iv_decimal=iv,
        underlying_spot_per_share=spot,
        dte_calendar=dte,
    )


# ---------------------------------------------------------------------------
# Black-Scholes tests
# ---------------------------------------------------------------------------


def test_bs_put_call_parity_scalar_and_array_including_boundaries() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Scalar live check
        s, k, t, r, sig = 125.0, 120.0, 0.25, 0.045, 0.35
        c = bs_price(s, k, t, r, sig, "call")
        p = bs_price(s, k, t, r, sig, "put")
        assert c.shape == ()
        assert p.shape == ()
        assert math.isclose(float(c - p), s - k * math.exp(-r * t), rel_tol=1e-12, abs_tol=1e-12)

        # Broadcasted array including T <= 0 and sigma <= 0 boundaries
        spots = np.array([80.0, 100.0, 100.0, 120.0, 105.0, 95.0])
        strikes = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
        ts = np.array([0.5, 0.0, -0.1, 0.25, 0.5, 0.0])
        rs = np.array([0.04, 0.05, 0.05, 0.045, 0.03, 0.04])
        sigs = np.array([0.4, 0.3, 0.3, 0.0, -0.2, 0.0])

        calls = bs_price(spots, strikes, ts, rs, sigs, "call")
        puts = bs_price(spots, strikes, ts, rs, sigs, "put")
        rhs = spots - strikes * np.exp(-rs * np.maximum(ts, 0.0))
        np.testing.assert_allclose(calls - puts, rhs, rtol=1e-12, atol=1e-12)


def test_bs_greeks_central_finite_differences() -> None:
    s = np.array([85.0, 100.0, 118.0])
    k = 100.0
    t = 14.0 / 365.0
    r = 0.045
    sig = 0.42

    eps_s = 1e-4
    eps_sig = 1e-5
    eps_t = 1e-6

    for opt in ("call", "put"):
        g = bs_greeks(s, k, t, r, sig, opt)
        p_up = bs_price(s + eps_s, k, t, r, sig, opt)
        p_dn = bs_price(s - eps_s, k, t, r, sig, opt)
        fd_delta = (p_up - p_dn) / (2.0 * eps_s)
        fd_gamma = (p_up - 2.0 * g.price + p_dn) / (eps_s**2)

        fd_vega = (
            bs_price(s, k, t, r, sig + eps_sig, opt) - bs_price(s, k, t, r, sig - eps_sig, opt)
        ) / (2.0 * eps_sig)

        # theta_per_year = dV/dt = -dV/dT
        fd_theta = -(
            bs_price(s, k, t + eps_t, r, sig, opt) - bs_price(s, k, t - eps_t, r, sig, opt)
        ) / (2.0 * eps_t)

        np.testing.assert_allclose(g.delta, fd_delta, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(g.gamma, fd_gamma, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g.vega, fd_vega, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(g.theta_per_year, fd_theta, rtol=1e-5, atol=1e-5)


def test_bs_boundaries_zero_runtime_warning_and_exact_values() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # 0-DTE / negative T: undiscounted intrinsic
        s = np.array([90.0, 100.0, 115.0])
        k = 100.0
        r = 0.05
        for t_val in (0.0, -0.05):
            gc = bs_greeks(s, k, t_val, r, 0.5, "call")
            gp = bs_greeks(s, k, t_val, r, 0.5, "put")
            np.testing.assert_allclose(gc.price, [0.0, 0.0, 15.0], atol=1e-12)
            np.testing.assert_allclose(gp.price, [10.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(gc.delta, [0.0, 0.5, 1.0], atol=1e-12)
            np.testing.assert_allclose(gp.delta, [-1.0, -0.5, 0.0], atol=1e-12)
            for arr in (gc.gamma, gc.vega, gc.theta_per_year, gp.gamma, gp.vega, gp.theta_per_year):
                np.testing.assert_array_equal(arr, np.zeros(3))

        # T > 0, sigma <= 0: discounted intrinsic
        t_pos = 1.0
        k_pv = k * math.exp(-r * t_pos)
        s_disc = np.array([k_pv - 5.0, k_pv, k_pv + 5.0])
        for sig_val in (0.0, -0.2):
            gc = bs_greeks(s_disc, k, t_pos, r, sig_val, "call")
            gp = bs_greeks(s_disc, k, t_pos, r, sig_val, "put")
            np.testing.assert_allclose(gc.price, [0.0, 0.0, 5.0], atol=1e-12)
            np.testing.assert_allclose(gp.price, [5.0, 0.0, 0.0], atol=1e-12)
            np.testing.assert_allclose(gc.delta, [0.0, 0.5, 1.0], atol=1e-12)
            np.testing.assert_allclose(gp.delta, [-1.0, -0.5, 0.0], atol=1e-12)
            for arr in (gc.gamma, gc.vega, gc.theta_per_year, gp.gamma, gp.vega, gp.theta_per_year):
                np.testing.assert_array_equal(arr, np.zeros(3))


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"spot": True},
        {"strike": np.bool_(True)},
        {"t_years": np.array([True, False])},
        {"sigma": [0.2, True]},
        {"rate": np.array([0.05, False], dtype=object)},
        {"spot": 0.0},
        {"spot": -10.0},
        {"strike": 0.0},
        {"spot": float("nan")},
        {"sigma": float("inf")},
        {"rate": float("-inf")},
        {"option_type": "straddle"},
    ],
)
def test_bs_rejects_booleans_and_invalid_inputs(bad_kwargs: dict[str, Any]) -> None:
    kwargs: dict[str, Any] = {
        "spot": 100.0,
        "strike": 100.0,
        "t_years": 0.1,
        "rate": 0.04,
        "sigma": 0.3,
        "option_type": "call",
    }
    kwargs.update(bad_kwargs)
    with pytest.raises(ValueError):
        bs_price(**kwargs)
    with pytest.raises(ValueError):
        bs_greeks(**kwargs)


def test_chain_atm_straddle_implied_move_and_tie_breaking() -> None:
    # Spot = 102.5 is equidistant from 100.0 and 105.0 -> lower strike (100.0) wins
    chain = [
        _make_quote(strike=100.0, option_type="call", bid=4.0, ask=4.4, iv=0.4, spot=102.5),
        _make_quote(strike=100.0, option_type="put", bid=1.8, ask=2.2, iv=0.4, spot=102.5),
        _make_quote(strike=105.0, option_type="call", bid=1.0, ask=1.4, iv=0.4, spot=102.5),
        _make_quote(strike=105.0, option_type="put", bid=3.8, ask=4.2, iv=0.4, spot=102.5),
    ]
    move = chain_atm_straddle_implied_move_decimal(chain, 102.5)
    expected = (4.2 + 2.0) / 102.5
    assert math.isclose(move, expected, rel_tol=1e-12)

    # Unpaired chain raises ValueError
    unpaired = [_make_quote(strike=100.0, option_type="call", bid=4.0, ask=4.4, iv=0.4)]
    with pytest.raises(ValueError, match="both call and put"):
        chain_atm_straddle_implied_move_decimal(unpaired, 100.0)

    with pytest.raises(ValueError):
        chain_atm_straddle_implied_move_decimal([], 100.0)
    with pytest.raises(ValueError):
        chain_atm_straddle_implied_move_decimal(chain, True)  # type: ignore[arg-type]

    # Reject snapshot="exit" and duplicate (option_type, strike_per_share)
    exit_quote = _make_quote(
        strike=100.0, option_type="call", bid=4.0, ask=4.4, iv=0.4, spot=102.5, snapshot="exit"
    )
    with pytest.raises(ValueError, match="snapshot == 'entry'"):
        chain_atm_straddle_implied_move_decimal([exit_quote, chain[1]], 102.5)
    with pytest.raises(ValueError, match="Duplicate"):
        chain_atm_straddle_implied_move_decimal([chain[0], chain[0], chain[1]], 102.5)


@pytest.mark.parametrize(
    ("spot", "strike", "t_years", "rate", "sigma"),
    [
        (100.0, 100.0, 1e-200, 0.0, 1e-250),
        (100.0, 100.0, 1.0 / 365.0, 0.0, 1e-322),
        (100.0, 100.0, 0.0, -1000.0, 0.3),
        (1e300, 1e-300, 0.5, 0.05, 0.3),
    ],
)
def test_bs_extreme_numerical_counterexamples_zero_warnings_and_finite(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for opt in ("call", "put"):
            p = bs_price(spot, strike, t_years, rate, sigma, opt)
            g = bs_greeks(spot, strike, t_years, rate, sigma, opt)
            assert np.all(np.isfinite(p))
            assert np.all(np.isfinite(g.price))
            assert np.all(np.isfinite(g.delta))
            assert np.all(np.isfinite(g.gamma))
            assert np.all(np.isfinite(g.vega))
            assert np.all(np.isfinite(g.theta_per_year))
            np.testing.assert_allclose(p, g.price, rtol=1e-12, atol=1e-12)


def test_sigma_t_move_decimal() -> None:
    assert math.isclose(sigma_t_move_decimal(0.50, 0.25), 0.25, rel_tol=1e-12)
    assert sigma_t_move_decimal(0.50, 0.0) == 0.0
    assert sigma_t_move_decimal(0.50, -0.5) == 0.0
    with pytest.raises(ValueError):
        sigma_t_move_decimal(-0.1, 0.25)
    with pytest.raises(ValueError):
        sigma_t_move_decimal(True, 0.25)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Smile pricer tests
# ---------------------------------------------------------------------------


def test_fit_entry_smile_exact_quadratic_recovery() -> None:
    spot = 150.0
    iv0_true = 0.65
    a_true = -0.35
    b_true = 1.40
    strikes = [125.0, 135.0, 145.0, 150.0, 155.0, 165.0, 175.0]
    quotes: list[OptionQuote] = []
    for k in strikes:
        log_m = math.log(k / spot)
        iv = iv0_true * (1.0 + a_true * log_m + b_true * log_m * log_m)
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, 4.0 / 365.0, 0.045, iv, opt))
            hs = mid * 0.04
            quotes.append(
                _make_quote(
                    strike=k,
                    option_type=opt,
                    bid=max(0.0, mid - hs),
                    ask=mid + hs,
                    iv=iv,
                    spot=spot,
                    dte=4,
                )
            )

    model = fit_entry_smile(quotes, spot, entry_iv30_decimal=0.45)
    assert model.fit_degree == 2
    assert model.n_unique_strikes == len(strikes)
    assert math.isclose(model.iv0_entry_decimal, iv0_true, rel_tol=1e-10)
    assert math.isclose(model.skew_rel_a, a_true, rel_tol=1e-10)
    assert math.isclose(model.curv_rel_b, b_true, rel_tol=1e-10)
    assert math.isclose(model.near_atm_rel_half_spread, 0.04, rel_tol=1e-6)
    assert not model.term_structure_inverted
    assert model.implied_event_var_decimal > 0.0


def test_fit_entry_smile_degeneracy_fallbacks_on_unique_strikes() -> None:
    spot = 100.0
    # 2 unique strikes with 4 quotes (call + put at each) -> MUST use linear (fit_degree=1)
    k1, k2 = 95.0, 105.0
    iv1, iv2 = 0.62, 0.56
    two_strike_chain = [
        _make_quote(strike=k1, option_type="call", bid=6.0, ask=6.4, iv=iv1, spot=spot, dte=4),
        _make_quote(strike=k1, option_type="put", bid=1.0, ask=1.2, iv=iv1, spot=spot, dte=4),
        _make_quote(strike=k2, option_type="call", bid=1.0, ask=1.2, iv=iv2, spot=spot, dte=4),
        _make_quote(strike=k2, option_type="put", bid=6.0, ask=6.4, iv=iv2, spot=spot, dte=4),
    ]
    m2 = fit_entry_smile(two_strike_chain, spot, entry_iv30_decimal=0.40)
    assert m2.n_unique_strikes == 2
    assert m2.fit_degree == 1
    assert m2.curv_rel_b == 0.0
    assert m2.skew_rel_a < 0.0

    # 1 unique strike with 2 quotes -> flat (fit_degree=0)
    one_strike_chain = two_strike_chain[:2]
    m1 = fit_entry_smile(one_strike_chain, spot, entry_iv30_decimal=0.40)
    assert m1.n_unique_strikes == 1
    assert m1.fit_degree == 0
    assert math.isclose(m1.iv0_entry_decimal, iv1, rel_tol=1e-12)
    assert m1.skew_rel_a == 0.0
    assert m1.curv_rel_b == 0.0

    # 0 positive IV quotes -> falls back to entry_iv30_decimal
    zero_iv_chain = [
        _make_quote(strike=100.0, option_type="call", bid=1.0, ask=1.2, iv=0.0, spot=spot, dte=4),
    ]
    m0 = fit_entry_smile(zero_iv_chain, spot, entry_iv30_decimal=0.38)
    assert m0.n_unique_strikes == 0
    assert m0.fit_degree == 0
    assert math.isclose(m0.iv0_entry_decimal, 0.38, rel_tol=1e-12)


def test_fit_entry_smile_inverted_term_structure_and_spread_clamps() -> None:
    spot = 100.0
    # Extreme inversion: weekly IV=1.80 at dte=10 => var_w > var_30 for iv30=0.40
    # Also all strikes far from ATM (> 12% log-moneyness) with huge bid-ask spread -> clamp to 0.50
    far_quotes = [
        _make_quote(
            strike=70.0, option_type="put", bid=0.01, ask=0.99, iv=1.80, spot=spot, dte=10
        ),
        _make_quote(
            strike=135.0, option_type="call", bid=0.01, ask=0.99, iv=1.80, spot=spot, dte=10
        ),
    ]
    m_inv = fit_entry_smile(far_quotes, spot, entry_iv30_decimal=0.40)
    assert m_inv.term_structure_inverted is True
    assert m_inv.implied_event_var_decimal == 0.0
    assert math.isfinite(m_inv.implied_diffusive_iv_decimal)
    assert math.isclose(m_inv.implied_diffusive_iv_decimal, 0.40, rel_tol=1e-12)
    assert math.isclose(m_inv.near_atm_rel_half_spread, MAX_REL_HALF_SPREAD, rel_tol=1e-12)

    # dte >= 30 also triggers conservative inverted fallback
    dte30_quotes = [
        _make_quote(strike=100.0, option_type="call", bid=5.0, ask=5.2, iv=0.45, spot=spot, dte=30),
    ]
    m30 = fit_entry_smile(dte30_quotes, spot, entry_iv30_decimal=0.40)
    assert m30.term_structure_inverted is True
    assert m30.implied_event_var_decimal == 0.0
    assert math.isclose(m30.implied_diffusive_iv_decimal, 0.40, rel_tol=1e-12)


@pytest.mark.parametrize(
    ("strikes", "ivs"),
    [
        ([125.0, 130.0, 135.0], [0.40, 0.52, 0.58]),
        ([75.0, 80.0, 85.0], [0.65, 0.58, 0.45]),
        ([125.0, 130.0, 135.0], [0.40, 0.55, 1.00]),
        ([130.0, 140.0], [0.40, 0.55]),
    ],
)
def test_fit_entry_smile_one_sided_otm_degree_degradation(
    strikes: list[float],
    ivs: list[float],
) -> None:
    spot = 100.0
    quotes = [
        _make_quote(
            strike=k,
            option_type="call" if k >= spot else "put",
            bid=1.0,
            ask=1.2,
            iv=iv,
            spot=spot,
            dte=4,
        )
        for k, iv in zip(strikes, ivs, strict=True)
    ]
    model = fit_entry_smile(quotes, spot, entry_iv30_decimal=0.45)
    assert model.fit_degree < 2
    assert IV_CLIP_MIN <= model.iv0_entry_decimal <= IV_CLIP_MAX
    assert math.isfinite(model.skew_rel_a)
    assert math.isfinite(model.curv_rel_b)

    exit_iv0 = predict_exit_atm_iv(model, exit_dte_calendar=3)
    exit_grid = evaluate_smile_iv(
        exit_iv0, model.skew_rel_a, model.curv_rel_b, np.asarray(strikes), spot
    )
    assert np.all(np.isfinite(exit_grid))
    assert np.all(exit_grid <= 2.5)


def test_fit_entry_smile_conditions_extreme_skew_and_curvature() -> None:
    spot = 100.0

    def _chain(strikes: list[float], ivs: list[float]) -> list[OptionQuote]:
        quotes: list[OptionQuote] = []
        for strike, iv in zip(strikes, ivs, strict=True):
            for opt in ("call", "put"):
                quotes.append(
                    _make_quote(
                        strike=strike,
                        option_type=opt,
                        bid=1.0,
                        ask=1.2,
                        iv=iv,
                        spot=spot,
                        dte=4,
                    )
                )
        return quotes

    # Extreme curvature b=7.0 (> 6.0): quadratic rejected, linear (zero slope) accepted.
    strikes = [90.0, 100.0, 110.0]
    ks = [math.log(k / spot) for k in strikes]
    ivs_curv = [0.5 * (1.0 + 7.0 * k * k) for k in ks]
    m_curv = fit_entry_smile(_chain(strikes, ivs_curv), spot, 0.45)
    assert m_curv.fit_degree == 1
    assert m_curv.curv_rel_b == 0.0
    assert abs(m_curv.skew_rel_a) < 0.2

    # Linear skew a=3.0 (> 2.5) on 2 strikes degrades to flat nearest strike.
    two_strikes = [90.0, 110.0]
    ks2 = [math.log(k / spot) for k in two_strikes]
    ivs2 = [0.5 * (1.0 + 3.0 * k) for k in ks2]
    m_flat = fit_entry_smile(_chain(two_strikes, ivs2), spot, 0.45)
    assert m_flat.fit_degree == 0
    assert m_flat.skew_rel_a == 0.0
    assert m_flat.curv_rel_b == 0.0
    assert IV_CLIP_MIN <= m_flat.iv0_entry_decimal <= IV_CLIP_MAX

    # Asymmetric 3-strike quadratic with |a|>2.5 rejected, linear slope within guard accepted.
    asym_strikes = [90.0, 100.0, 105.0]
    asym_ivs = [0.45, 0.25, 0.50]
    m_asym = fit_entry_smile(_chain(asym_strikes, asym_ivs), spot, 0.45)
    assert m_asym.fit_degree == 1
    assert abs(m_asym.skew_rel_a) <= 2.5 + 1e-12


def test_fit_entry_smile_rejects_mismatched_ticker_quote_date_and_expiration() -> None:
    q1 = _make_quote(strike=100.0, option_type="call", bid=2.0, ask=2.2, iv=0.45, spot=100.0, dte=4)
    q2_ticker = replace(q1, strike_per_share=105.0, ticker="OTHER")
    with pytest.raises(ValueError, match="uniform ticker"):
        fit_entry_smile([q1, q2_ticker], 100.0, 0.40)

    q2_qdate = replace(
        q1,
        strike_per_share=105.0,
        quote_date=q1.quote_date + timedelta(days=1),
        expiration_date=q1.expiration_date + timedelta(days=1),
    )
    with pytest.raises(ValueError, match="uniform quote_date"):
        fit_entry_smile([q1, q2_qdate], 100.0, 0.40)

    q2_exp = replace(
        q1,
        strike_per_share=105.0,
        expiration_date=q1.expiration_date + timedelta(days=7),
        dte_calendar=q1.dte_calendar + 7,
    )
    with pytest.raises(ValueError, match="uniform expiration_date"):
        fit_entry_smile([q1, q2_exp], 100.0, 0.40)


def test_evaluate_smile_iv_clipping_under_extreme_moves() -> None:
    spots = np.array([1.0, 20.0, 100.0, 500.0, 5000.0])
    ivs = evaluate_smile_iv(0.50, -0.8, 3.0, 100.0, spots)
    assert np.all(np.isfinite(ivs))
    assert np.all(ivs >= IV_CLIP_MIN)
    assert np.all(ivs <= IV_CLIP_MAX)
    assert np.any(ivs == IV_CLIP_MAX)

    ivs_neg = evaluate_smile_iv(0.50, -10.0, 0.0, 1000.0, 100.0)
    assert float(ivs_neg) == IV_CLIP_MIN


def test_pit_smile_exit_pricing_on_synthetic_market_chains() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=6, seed=7))
    chains = market.option_chains
    bars = market.daily_bars

    checked_non_zero_dte = 0
    checked_zero_dte = 0

    for event_id, grp in chains.groupby("event_id", sort=True):
        entry_df = grp.loc[grp["snapshot"] == "entry"]
        exit_df = grp.loc[grp["snapshot"] == "exit"]
        assert isinstance(entry_df, pd.DataFrame)
        assert isinstance(exit_df, pd.DataFrame)
        if entry_df.empty or exit_df.empty:
            continue

        entry_quotes = to_option_quotes(entry_df)
        exit_quotes = to_option_quotes(exit_df)
        entry_spot = entry_quotes[0].underlying_spot_per_share
        entry_date_iso = entry_quotes[0].quote_date.isoformat()
        ticker = entry_quotes[0].ticker
        bar_row = bars.loc[
            (bars["ticker"] == ticker) & (bars["trade_date"].astype(str) == entry_date_iso)
        ]
        assert isinstance(bar_row, pd.DataFrame)
        assert not bar_row.empty, f"Missing daily bar for {event_id}"
        entry_iv30 = float(bar_row["iv30"].to_numpy()[0])

        model = fit_entry_smile(entry_quotes, entry_spot, entry_iv30)
        exit_dte = exit_quotes[0].dte_calendar
        exit_spot = exit_quotes[0].underlying_spot_per_share

        if exit_dte == 0:
            checked_zero_dte += 1
            assert predict_exit_atm_iv(model, 0) == 0.0
            for eq in exit_quotes:
                bid_g, ask_g, mid_g = price_exit_option_grid(
                    model,
                    eq.option_type,
                    eq.strike_per_share,
                    np.array([exit_spot]),
                    exit_dte_calendar=0,
                    risk_free_rate_decimal=market.config.risk_free_rate,
                )
                expected_intr = (
                    max(exit_spot - eq.strike_per_share, 0.0)
                    if eq.option_type == "call"
                    else max(eq.strike_per_share - exit_spot, 0.0)
                )
                assert math.isclose(float(mid_g[0]), expected_intr, abs_tol=1e-9)
                assert math.isclose(float(bid_g[0]), expected_intr, abs_tol=1e-9)
                assert math.isclose(float(ask_g[0]), expected_intr, abs_tol=1e-9)
                # Exit quotes at 0-DTE should be close to intrinsic
                assert abs(eq.mid_per_share - expected_intr) < 0.25
        else:
            checked_non_zero_dte += 1
            pred_iv0 = predict_exit_atm_iv(model, exit_dte, term_structure_crush_ratio=1.0)
            assert IV_CLIP_MIN <= pred_iv0 <= IV_CLIP_MAX
            # Check ATM exit option pricing accuracy
            atm_exit = min(
                exit_quotes,
                key=lambda q: abs(q.strike_per_share - exit_spot),
            )
            bid_g, ask_g, mid_g = price_exit_option_grid(
                model,
                atm_exit.option_type,
                atm_exit.strike_per_share,
                np.array([exit_spot]),
                exit_dte_calendar=exit_dte,
                risk_free_rate_decimal=market.config.risk_free_rate,
            )
            assert float(bid_g[0]) <= float(mid_g[0]) <= float(ask_g[0])
            # Predicted mid should track synthetic crushed ATM mid reasonably closely
            rel_err = abs(float(mid_g[0]) - atm_exit.mid_per_share) / max(
                atm_exit.mid_per_share, 1.0
            )
            assert rel_err < 0.25

    assert checked_non_zero_dte > 0
    assert checked_zero_dte > 0


# ---------------------------------------------------------------------------
# AST Isolation Guard
# ---------------------------------------------------------------------------


def test_ast_isolation_no_src_sim_or_research_imports_and_model_free_ramp() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    target_dirs = [
        repo_root / "src" / "pricing",
        repo_root / "src" / "risk",
        repo_root / "src" / "models",
        repo_root / "src" / "strategy",
    ]

    forbidden_prefixes = ("src.sim", "research")
    checked_files: list[Path] = []
    for directory in target_dirs:
        assert directory.is_dir(), f"Expected directory {directory}"
        for py_file in sorted(directory.rglob("*.py")):
            checked_files.append(py_file)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for prefix in forbidden_prefixes:
                            assert not (
                                alias.name == prefix or alias.name.startswith(f"{prefix}.")
                            ), f"Forbidden import {alias.name!r} in {py_file}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for prefix in forbidden_prefixes:
                        assert not (
                            mod == prefix or mod.startswith(f"{prefix}.")
                        ), f"Forbidden from-import {mod!r} in {py_file}"

    assert len(checked_files) >= 12

    # Strict model-free isolation for continuous_vol_ramp.py
    ramp_file = repo_root / "src" / "strategy" / "continuous_vol_ramp.py"
    ramp_tree = ast.parse(ramp_file.read_text(encoding="utf-8"), filename=str(ramp_file))
    ramp_forbidden = ("src.models.nig_peer", "src.models.ensemble", "nig_peer", "ensemble")
    for node in ast.walk(ramp_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "src.models", (
                    f"continuous_vol_ramp.py must not import src.models package: {alias.name!r}"
                )
                for bad in ramp_forbidden:
                    assert bad not in alias.name, (
                        f"Forbidden model import {alias.name!r} in continuous_vol_ramp.py"
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod != "src.models", (
                "continuous_vol_ramp.py must import src.models.vol_stretch directly, not src.models"
            )
            for bad in ramp_forbidden:
                assert bad not in mod, (
                    f"Forbidden model from-import {mod!r} in continuous_vol_ramp.py"
                )
            for alias in node.names:
                for bad in ("nig_peer", "ensemble"):
                    assert bad not in alias.name, (
                        f"Forbidden imported symbol {alias.name!r} in continuous_vol_ramp.py"
                    )


# ---------------------------------------------------------------------------
# Slice 3: vol_stretch, nig_peer, and two-component mixture quadrature tests
# ---------------------------------------------------------------------------


def _make_daily_bars(
    closes: list[float],
    *,
    ticker: str = "TEST",
    start_date: date = date(2025, 1, 2),
    gap_step_days: int = 1,
    iv30: float = 0.40,
) -> tuple[Any, ...]:
    from src.schemas import DailyBar

    bars = []
    cur = start_date
    for c in closes:
        bars.append(
            DailyBar(
                ticker=ticker,
                trade_date=cur,
                open_per_share=c,
                high_per_share=c * 1.01,
                low_per_share=c * 0.99,
                close_per_share=c,
                volume_shares=1_000_000,
                iv30_decimal=iv30,
            )
        )
        cur = cur + timedelta(days=gap_step_days)
    return tuple(bars)


def _make_simple_ctx(
    *,
    closes: list[float],
    spot: float = 100.0,
    dte: int = 3,
    exit_dte: int = 2,
    straddle_iv: float = 0.70,
    iv30: float = 0.40,
    peer_reports: tuple[Any, ...] = (),
    training_observations: tuple[Any, ...] = (),
) -> Any:
    from src.schemas import EventContext

    bars = _make_daily_bars(closes, iv30=iv30)
    entry_date = bars[-1].trade_date
    exit_date = entry_date + timedelta(days=max(1, dte - exit_dte))
    exp_date = entry_date + timedelta(days=dte)
    if exit_date > exp_date:
        exit_date = exp_date
    strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0]
    chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, dte / 365.0, 0.045, straddle_iv, opt))
            hs = max(0.01, mid * 0.03)
            chain.append(
                OptionQuote(
                    ticker="TEST",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=max(0.0, mid - hs),
                    ask_per_share=mid + hs,
                    iv_decimal=straddle_iv,
                    underlying_spot_per_share=spot,
                    dte_calendar=dte,
                )
            )
    return EventContext(
        event_id="TEST_2025Q1",
        ticker="TEST",
        fiscal_quarter="2025Q1",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(chain),
        peer_reports=peer_reports,
        training_observations=training_observations,
    )


def test_vol_stretch_exact_dt1_rms_skips_and_dte_invariance() -> None:
    from src.models.vol_stretch import compute_trailing_rv20, compute_vol_stretch

    # Exact dt = 1 RMS RV_20 over 21 bars, invariant to calendar spacing (holiday gaps)
    rng = np.random.default_rng(123)
    log_rets = rng.normal(0.0, 0.02, size=20)
    closes = [100.0]
    for r in log_rets:
        closes.append(closes[-1] * math.exp(float(r)))
    # Rescale so final close is 100.0 (preserves log returns)
    scale = 100.0 / closes[-1]
    closes = [c * scale for c in closes]

    bars_1d = _make_daily_bars(closes, gap_step_days=1)
    bars_3d = _make_daily_bars(closes, gap_step_days=3)
    expected_daily_rv = float(np.sqrt(np.mean(log_rets * log_rets)))

    rv_1d, count_1d = compute_trailing_rv20(bars_1d, window=20)
    rv_3d, count_3d = compute_trailing_rv20(bars_3d, window=20)
    assert rv_1d is not None and rv_3d is not None
    assert count_1d == 20 and count_3d == 20
    assert math.isclose(rv_1d, expected_daily_rv, rel_tol=1e-12)
    assert math.isclose(rv_3d, expected_daily_rv, rel_tol=1e-12)

    # < 21 bars -> valid=False with "< 21 bars"
    short_ctx = _make_simple_ctx(closes=closes[-20:], spot=100.0)
    est_short = compute_vol_stretch(short_ctx, window=20)
    assert est_short.valid is False
    assert est_short.daily_rv_decimal is None
    assert est_short.stretch_rv20 is None
    assert est_short.rv20_sample_count == 19
    assert est_short.skip_reason == "< 21 bars"

    # Constant prices -> daily_rv == 0 -> valid=False with "daily_rv <= 0"
    flat_ctx = _make_simple_ctx(closes=[100.0] * 25, spot=100.0)
    est_flat = compute_vol_stretch(flat_ctx, window=20)
    assert est_flat.valid is False
    assert est_flat.daily_rv_decimal is None
    assert est_flat.stretch_rv20 is None
    assert est_flat.skip_reason == "daily_rv <= 0"

    # DTE invariance: holding event variance and diffusive variance consistent across
    # 1, 2, 3 DTE -> identical dimensionless event/diffusive stretch_rv20
    event_sigma = 0.06
    diffusive_iv = 0.36
    t_30 = 30.0 / 365.0
    iv30_consistent = math.sqrt((event_sigma**2 + diffusive_iv**2 * t_30) / t_30)
    expected_stretch = event_sigma / (diffusive_iv / math.sqrt(252.0))
    stretches = []
    for dte in (1, 2, 3):
        t_w = dte / 365.0
        iv_for_dte = math.sqrt((event_sigma**2 + diffusive_iv**2 * t_w) / t_w)
        ctx = _make_simple_ctx(
            closes=closes,
            spot=100.0,
            dte=dte,
            exit_dte=max(0, dte - 1),
            straddle_iv=iv_for_dte,
            iv30=iv30_consistent,
        )
        est = compute_vol_stretch(ctx, window=20)
        assert est.valid is True and est.stretch_rv20 is not None
        assert math.isclose(est.stretch_rv20, expected_stretch, rel_tol=1e-12, abs_tol=1e-12)
        stretches.append(est.stretch_rv20)
    assert math.isclose(stretches[0], stretches[1], rel_tol=1e-9)
    assert math.isclose(stretches[1], stretches[2], rel_tol=1e-9)


def test_vol_stretch_single_sided_sparse_chain_skips_cleanly_and_inverted_term_structure() -> None:
    from src.models.vol_stretch import compute_vol_stretch
    from src.strategy.continuous_vol_ramp import ContinuousVolRamp

    rng = np.random.default_rng(7)
    log_rets = rng.normal(0.0, 0.02, size=20)
    closes = [100.0]
    for r in log_rets:
        closes.append(closes[-1] * math.exp(float(r)))
    scale = 100.0 / closes[-1]
    closes = [c * scale for c in closes]

    full_ctx = _make_simple_ctx(closes=closes, spot=100.0, dte=3)
    calls_only = tuple(q for q in full_ctx.entry_chain if q.option_type == "call")
    sparse_ctx = replace(full_ctx, entry_chain=calls_only)
    assert all(q.option_type == "call" for q in sparse_ctx.entry_chain)

    est_sparse = compute_vol_stretch(sparse_ctx, window=20)
    assert est_sparse.valid is False
    assert est_sparse.stretch_rv20 is None
    assert est_sparse.skip_reason == "no_paired_atm_straddle"
    dec_sparse = ContinuousVolRamp().decide(sparse_ctx)
    assert dec_sparse.structure_name == "NO_TRADE"
    assert "no_paired_atm_straddle" in dec_sparse.rationale

    # Non-entry snapshot metadata errors are NOT swallowed as sparse-chain skips.
    non_entry = replace(calls_only[0], snapshot="exit")
    with pytest.raises(ValueError, match="snapshot == 'entry'"):
        chain_atm_straddle_implied_move_decimal((non_entry,), 100.0)

    # Inverted term structure cannot split event/diffusive variance -> clean skip.
    inverted_ctx = _make_simple_ctx(closes=closes, spot=100.0, dte=3, straddle_iv=1.80, iv30=0.40)
    est_inverted = compute_vol_stretch(inverted_ctx, window=20)
    assert est_inverted.valid is False
    assert est_inverted.stretch_rv20 is None
    assert est_inverted.skip_reason == "term_structure_inverted"
    dec_inverted = ContinuousVolRamp().decide(inverted_ctx)
    assert dec_inverted.structure_name == "NO_TRADE"
    assert "term_structure_inverted" in dec_inverted.rationale


def test_nig_peer_exact_conjugate_updates_null_scale_and_monotonicity() -> None:
    from src.models.nig_peer import (
        NIGPrior,
        compute_raw_peer_composite,
        fit_nig_posterior,
        predict_nig_mixture,
    )
    from src.schemas import EarningsReport, HistoricalEventRecord

    def _peer(
        ev_id: str,
        ticker: str,
        role: str,
        eps_s: float,
        rev_s: float,
        guide_s: float | None,
        rep_date: date,
    ) -> EarningsReport:
        return EarningsReport(
            event_id=ev_id,
            ticker=ticker,
            role=role,  # type: ignore[arg-type]
            fiscal_quarter="2024Q1",
            report_date=rep_date,
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + eps_s,
            revenue_estimate_millions=100.0,
            revenue_actual_millions=100.0 * (1.0 + rev_s),
            guidance_estimate_millions=100.0 if guide_s is not None else None,
            guidance_actual_millions=100.0 * (1.0 + guide_s) if guide_s is not None else None,
        )

    # peer_primary selection, fallback, and empty
    assert compute_raw_peer_composite(()) == 0.0
    p_prim = _peer("P1", "PA", "peer_primary", 0.06, 0.03, 0.09, date(2024, 1, 5))
    p_sec = _peer("P2", "PB", "peer_secondary", -0.20, -0.20, None, date(2024, 1, 5))
    assert math.isclose(compute_raw_peer_composite([p_prim, p_sec]), 0.06, rel_tol=1e-12)
    assert math.isclose(compute_raw_peer_composite([p_sec]), -0.20, rel_tol=1e-12)

    prior = NIGPrior(
        beta0=0.0,
        kappa0=4.0,
        nu0=4.0,
        s0=0.075,
        composite_scale_prior=0.05,
        composite_scale_nu0=4.0,
    )

    # Build 15 synthetic historical observations; verify hand-derived formulas at n=0,1,5,15
    rng = np.random.default_rng(99)
    all_obs: list[HistoricalEventRecord] = []
    for i in range(15):
        ed = date(2021, 1, 10) + timedelta(days=90 * i)
        xd = ed + timedelta(days=1)
        c_i = float(rng.normal(0.0, 0.06))
        r_i = 0.04 * (c_i / 0.05) + float(rng.normal(0.0, 0.05))
        rep = _peer(f"PEER_{i}", "PA", "peer_primary", c_i, c_i, c_i, ed - timedelta(days=2))
        all_obs.append(
            HistoricalEventRecord(
                event_id=f"TGT_{i}",
                ticker="TGT",
                fiscal_quarter=f"Q{i}",
                entry_date=ed,
                exit_date=xd,
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(r_i),
                peer_reports=(rep,),
            )
        )

    for n in (0, 1, 5, 15):
        sub = all_obs[:n]
        post = fit_nig_posterior(sub, prior=prior)
        c_vals = [compute_raw_peer_composite(o.peer_reports) for o in sub]
        r_vals = [o.realized_log_return for o in sub]
        exp_rms = math.sqrt(
            (
                prior.composite_scale_nu0 * prior.composite_scale_prior**2
                + sum(c * c for c in c_vals)
            )
            / (prior.composite_scale_nu0 + n)
        )
        x_vals = [c / exp_rms for c in c_vals]
        exp_kappa = prior.kappa0 + sum(x * x for x in x_vals)
        exp_beta = (
            prior.kappa0 * prior.beta0
            + sum(x * r for x, r in zip(x_vals, r_vals, strict=True))
        ) / exp_kappa
        exp_nu = prior.nu0 + n
        exp_sse = (
            prior.nu0 * prior.s0**2
            + sum((r - exp_beta * x) ** 2 for x, r in zip(x_vals, r_vals, strict=True))
            + prior.kappa0 * (exp_beta - prior.beta0) ** 2
        )
        exp_s = math.sqrt(exp_sse / exp_nu)
        exp_null_s = math.sqrt((prior.nu0 * prior.s0**2 + sum(r * r for r in r_vals)) / exp_nu)

        assert post.n_obs == n
        assert math.isclose(post.composite_rms_scale, exp_rms, rel_tol=1e-12)
        assert math.isclose(post.kappa_n, exp_kappa, rel_tol=1e-12)
        assert math.isclose(post.beta_n, exp_beta, rel_tol=1e-12)
        assert math.isclose(post.nu_n, exp_nu, rel_tol=1e-12)
        assert math.isclose(post.s_n, exp_s, rel_tol=1e-12)
        assert math.isclose(post.null_scale, exp_null_s, rel_tol=1e-12)
        assert math.isclose(post.null_df, exp_nu, rel_tol=1e-12)

    # PIT RMS scaling invariance: scaling raw surprises & prior scale by 3x preserves posterior
    post_base = fit_nig_posterior(all_obs, prior=prior)
    scaled_obs = []
    for o in all_obs:
        r0 = o.peer_reports[0]
        c_scaled = 3.0 * r0.eps_surprise_decimal
        rep_s = _peer(r0.event_id, r0.ticker, r0.role, c_scaled, c_scaled, c_scaled, r0.report_date)
        scaled_obs.append(replace(o, peer_reports=(rep_s,)))
    prior_scaled = replace(prior, composite_scale_prior=3.0 * prior.composite_scale_prior)
    post_scaled = fit_nig_posterior(scaled_obs, prior=prior_scaled)
    assert math.isclose(
        post_scaled.composite_rms_scale, 3.0 * post_base.composite_rms_scale, rel_tol=1e-12
    )
    assert math.isclose(post_scaled.beta_n, post_base.beta_n, rel_tol=1e-12)
    assert math.isclose(post_scaled.kappa_n, post_base.kappa_n, rel_tol=1e-12)
    assert math.isclose(post_scaled.s_n, post_base.s_n, rel_tol=1e-12)

    # Strict leverage monotonicity in |x| and stability at x = ±50
    xs = [0.0, 0.5, 1.5, 3.0, 10.0, 50.0]
    scales = [
        predict_nig_mixture(post_base, (), p_null=0.30, override_signal_x=x).nig_scale
        for x in xs
    ]
    for a, b in zip(scales, scales[1:], strict=False):
        assert b > a

    for ext_x in (-50.0, 50.0):
        pred = predict_nig_mixture(post_base, (), p_null=0.30, override_signal_x=ext_x)
        assert math.isfinite(pred.nig_mean)
        assert math.isfinite(pred.nig_scale) and pred.nig_scale > 0.0
        assert pred.null_mean == 0.0


def test_two_component_mixture_quadrature_matches_manual_and_differs_from_collapsed_t() -> None:
    from scipy import stats

    from src.risk import evaluate_mark_to_market_pnl_grid
    from src.schemas import EarningsReport, HistoricalEventRecord
    from src.strategy.kelly_optimizer import KellyConfig, KellyStructureOptimizer

    # Construct strong positive NIG posterior + strong positive signal x
    obs: list[HistoricalEventRecord] = []
    for i in range(10):
        ed = date(2022, 1, 10) + timedelta(days=90 * i)
        xd = ed + timedelta(days=1)
        sign = 1.0 if i % 2 == 0 else -1.0
        c_i = 0.08 * sign
        r_i = 0.09 * sign
        rep = EarningsReport(
            event_id=f"P_{i}",
            ticker="PEER",
            role="peer_primary",
            fiscal_quarter=f"Q{i}",
            report_date=ed - timedelta(days=2),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + c_i,
            revenue_estimate_millions=100.0,
            revenue_actual_millions=100.0 * (1.0 + c_i),
        )
        obs.append(
            HistoricalEventRecord(
                event_id=f"H_{i}",
                ticker="TEST",
                fiscal_quarter=f"Q{i}",
                entry_date=ed,
                exit_date=xd,
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(r_i),
                peer_reports=(rep,),
            )
        )

    closes = [100.0 * math.exp(0.01 * ((-1) ** i)) for i in range(25)]
    closes[-1] = 100.0
    ctx = _make_simple_ctx(
        closes=closes,
        spot=100.0,
        dte=4,
        exit_dte=3,
        straddle_iv=0.60,
        iv30=0.40,
        training_observations=tuple(obs),
    )

    cfg = KellyConfig(
        p_null=0.40,
        kelly_fraction=0.25,
        risk_aversion_gamma=1.0,
        n_grid_points=201,
        min_edge_bps=0.0,
    )
    opt = KellyStructureOptimizer(cfg)
    forecast, evals = opt.evaluate_all_structures(ctx, override_signal_x=2.5)
    call_eval = next(e for e in evals if e.structure_name == "long_atm_call")
    assert call_eval.optimal_units > 0

    # Manual exact two-component mixture quadrature
    smile = fit_entry_smile(ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal)
    u = (np.arange(cfg.n_grid_points, dtype=np.float64) + 0.5) / float(cfg.n_grid_points)
    dt_hold = (ctx.entry_dte_calendar - ctx.exit_dte_calendar) / 365.0
    t_scale = (
        math.sqrt((forecast.nig_df - 2.0) / forecast.nig_df)
        if forecast.nig_df > 2.0
        else 1.0
    )
    r_eps = np.clip(
        forecast.nig_scale * t_scale * stats.t.ppf(u, df=forecast.nig_df),
        -cfg.log_return_clip,
        cfg.log_return_clip,
    )
    shift_eps = (
        ctx.risk_free_rate_decimal * dt_hold - math.log(float(np.mean(np.exp(r_eps))))
    )
    r_nig = np.clip(
        forecast.nig_mean + r_eps + shift_eps,
        -cfg.log_return_clip,
        cfg.log_return_clip,
    )
    t_exit = ctx.exit_dte_calendar / 365.0
    var_w = (smile.iv0_entry_decimal * smile.iv0_entry_decimal) * (
        ctx.entry_dte_calendar / 365.0
    )
    var_hold = max(
        1e-8,
        var_w
        - (smile.implied_diffusive_iv_decimal * smile.implied_diffusive_iv_decimal)
        * t_exit,
    )
    r_null_raw = np.clip(
        math.sqrt(var_hold) * stats.norm.ppf(u),
        -cfg.log_return_clip,
        cfg.log_return_clip,
    )
    r_null = (
        r_null_raw
        - math.log(float(np.mean(np.exp(r_null_raw))))
        + ctx.risk_free_rate_decimal * dt_hold
    )
    leg = call_eval.unit_legs[0]
    b_nig, a_nig, _ = price_exit_option_grid(
        smile,
        leg.option_type,
        leg.strike_per_share,
        ctx.entry_spot_per_share * np.exp(r_nig),
        ctx.exit_dte_calendar,
        ctx.risk_free_rate_decimal,
    )
    b_null, a_null, _ = price_exit_option_grid(
        smile,
        leg.option_type,
        leg.strike_per_share,
        ctx.entry_spot_per_share * np.exp(r_null),
        ctx.exit_dte_calendar,
        ctx.risk_free_rate_decimal,
    )
    pnl_nig = evaluate_mark_to_market_pnl_grid(
        call_eval.unit_legs,
        b_nig[None, :],
        a_nig[None, :],
        commission_per_contract_dollars=ctx.commission_per_contract_dollars,
    )
    pnl_null = evaluate_mark_to_market_pnl_grid(
        call_eval.unit_legs,
        b_null[None, :],
        a_null[None, :],
        commission_per_contract_dollars=ctx.commission_per_contract_dollars,
    )

    q = call_eval.optimal_units
    sleeve = cfg.kelly_fraction * ctx.bankroll_dollars
    g_manual = cfg.kelly_fraction * (
        (1.0 - cfg.p_null) * float(np.mean(np.log(1.0 + q * pnl_nig / sleeve)))
        + cfg.p_null * float(np.mean(np.log(1.0 + q * pnl_null / sleeve)))
    )
    ce_manual_bps = 10_000.0 * math.expm1(g_manual)
    assert math.isclose(call_eval.ce_log_wealth_bps, ce_manual_bps, rel_tol=1e-10, abs_tol=1e-10)

    # Compare against collapsed single Student-t centered at mixture_mean -> must differ materially
    r_collapsed = np.clip(
        forecast.mixture_mean + forecast.nig_scale * stats.t.ppf(u, df=forecast.nig_df),
        -cfg.log_return_clip,
        cfg.log_return_clip,
    )
    b_col, a_col, _ = price_exit_option_grid(
        smile,
        leg.option_type,
        leg.strike_per_share,
        ctx.entry_spot_per_share * np.exp(r_collapsed),
        ctx.exit_dte_calendar,
        ctx.risk_free_rate_decimal,
    )
    pnl_col = evaluate_mark_to_market_pnl_grid(
        call_eval.unit_legs,
        b_col[None, :],
        a_col[None, :],
        commission_per_contract_dollars=ctx.commission_per_contract_dollars,
    )
    g_col = cfg.kelly_fraction * float(np.mean(np.log(1.0 + q * pnl_col / sleeve)))
    ce_col_bps = 10_000.0 * math.expm1(g_col)
    assert abs(ce_manual_bps - ce_col_bps) > 1.0


def test_missing_paired_atm_quotes_degrade_cleanly_and_metadata_errors_raise() -> None:
    from src.models.vol_stretch import compute_vol_stretch
    from src.strategy import ContinuousVolRamp, KellyConfig, KellyStructureOptimizer

    closes = [100.0 * math.exp(0.012 * ((-1) ** i)) for i in range(25)]
    closes[-1] = 100.0
    ctx = _make_simple_ctx(closes=closes, dte=3, exit_dte=2, straddle_iv=0.70)
    calls_only = replace(
        ctx, entry_chain=tuple(q for q in ctx.entry_chain if q.option_type == "call")
    )

    est = compute_vol_stretch(calls_only)
    assert est.valid is False
    assert est.skip_reason == "no_paired_atm_straddle"
    assert est.implied_move_decimal == 0.0
    assert est.stretch_rv20 is None
    assert math.isfinite(est.weekly_atm_iv_decimal)

    ramp_dec = ContinuousVolRamp().decide(calls_only)
    assert ramp_dec.structure_name == "NO_TRADE"

    optimizer = KellyStructureOptimizer(
        KellyConfig(p_null=0.30, n_grid_points=51, risk_aversion_gamma=1.0)
    )
    kelly_dec = optimizer.decide(calls_only)
    assert kelly_dec.structure_name == "NO_TRADE"
    assert math.isfinite(kelly_dec.ce_log_wealth_bps)

    # Invalid-chain metadata errors (duplicate quote) must propagate, not be swallowed.
    dup_chain = ctx.entry_chain + (ctx.entry_chain[0],)
    ctx_dup = replace(ctx, entry_chain=dup_chain)
    with pytest.raises(ValueError, match="Duplicate"):
        compute_vol_stretch(ctx_dup)
    with pytest.raises(ValueError, match="Duplicate"):
        optimizer.decide(ctx_dup)


def test_nig_variance_matching_zero_drift_and_market_null_martingale() -> None:
    from scipy import stats

    from src.models.ensemble import build_signal_forecast
    from src.schemas import EarningsReport, HistoricalEventRecord
    from src.strategy.kelly_optimizer import (
        build_market_null_log_return_grid,
        build_nig_log_return_grid,
    )

    closes = [100.0 * math.exp(0.012 * math.sin(i)) for i in range(25)]
    closes[-1] = 100.0
    obs: list[HistoricalEventRecord] = []
    for i in range(12):
        ed = date(2022, 1, 10) + timedelta(days=90 * i)
        xd = ed + timedelta(days=1)
        sign = 1.0 if i % 2 == 0 else -1.0
        c_i = 0.06 * sign
        r_i = 0.065 * sign
        rep = EarningsReport(
            event_id=f"P_{i}",
            ticker="PEER",
            role="peer_primary",
            fiscal_quarter=f"Q{i}",
            report_date=ed - timedelta(days=2),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + c_i,
            revenue_estimate_millions=100.0,
            revenue_actual_millions=100.0 * (1.0 + c_i),
        )
        obs.append(
            HistoricalEventRecord(
                event_id=f"H_{i}",
                ticker="TEST",
                fiscal_quarter=f"Q{i}",
                entry_date=ed,
                exit_date=xd,
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(r_i),
                peer_reports=(rep,),
            )
        )

    ctx = _make_simple_ctx(
        closes=closes,
        spot=100.0,
        dte=3,
        exit_dte=2,
        straddle_iv=0.60,
        iv30=0.40,
        training_observations=tuple(obs),
    )
    forecast_zero, _ = build_signal_forecast(ctx, p_null=0.30, override_signal_x=0.0)
    assert forecast_zero.nig_mean == 0.0
    assert forecast_zero.nig_df > 2.0

    u = (np.arange(8193, dtype=np.float64) + 0.5) / 8193.0
    dt_hold = (ctx.entry_dte_calendar - ctx.exit_dte_calendar) / 365.0
    clip = 4.0
    t_scale = math.sqrt((forecast_zero.nig_df - 2.0) / forecast_zero.nig_df)
    r_eps = np.clip(
        forecast_zero.nig_scale * t_scale * stats.t.ppf(u, df=forecast_zero.nig_df),
        -clip,
        clip,
    )
    assert math.isclose(
        float(np.std(r_eps)),
        forecast_zero.nig_scale,
        rel_tol=0.02,
    )

    r_nig = build_nig_log_return_grid(
        forecast_zero,
        u,
        risk_free_rate_decimal=ctx.risk_free_rate_decimal,
        dt_hold=dt_hold,
        log_return_clip=clip,
    )
    target_forward = math.exp(ctx.risk_free_rate_decimal * dt_hold)
    assert math.isclose(
        float(np.mean(np.exp(r_nig))), target_forward, rel_tol=1e-12, abs_tol=1e-12
    )

    smile = fit_entry_smile(ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal)
    r_null = build_market_null_log_return_grid(
        smile,
        u,
        entry_dte_calendar=ctx.entry_dte_calendar,
        exit_dte_calendar=ctx.exit_dte_calendar,
        risk_free_rate_decimal=ctx.risk_free_rate_decimal,
        log_return_clip=clip,
    )
    assert math.isclose(
        float(np.mean(np.exp(r_null))), target_forward, rel_tol=1e-12, abs_tol=1e-12
    )
    assert np.all(np.isfinite(r_null))


def test_crra_gamma_validation_limit_and_lottery_penalty() -> None:
    from src.models.ensemble import build_signal_forecast
    from src.schemas import EarningsReport, HistoricalEventRecord
    from src.strategy.kelly_optimizer import (
        KellyConfig,
        KellyStructureOptimizer,
        mixture_ce_log_wealth,
    )

    assert KellyConfig().risk_aversion_gamma == 2.0
    for bad_gamma in (True, 0.99, -1.0, float("nan"), float("inf"), "2.0"):
        with pytest.raises(ValueError):
            KellyConfig(risk_aversion_gamma=bad_gamma)  # type: ignore[arg-type]

    wealth = np.array([0.6, 1.0, 1.25, 1.8], dtype=np.float64)
    ce1 = mixture_ce_log_wealth(wealth, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0)
    ce_near = mixture_ce_log_wealth(
        wealth, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0 + 1e-8
    )
    ce2 = mixture_ce_log_wealth(wealth, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=2.0)
    ce3 = mixture_ce_log_wealth(wealth, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=3.0)
    assert math.isclose(ce1, ce_near, rel_tol=1e-6, abs_tol=1e-8)
    assert ce3 <= ce2 <= ce1

    obs: list[HistoricalEventRecord] = []
    for i in range(10):
        ed = date(2022, 1, 10) + timedelta(days=90 * i)
        xd = ed + timedelta(days=1)
        sign = 1.0 if i % 2 == 0 else -1.0
        c_i = 0.08 * sign
        r_i = 0.09 * sign
        rep = EarningsReport(
            event_id=f"P_{i}",
            ticker="PEER",
            role="peer_primary",
            fiscal_quarter=f"Q{i}",
            report_date=ed - timedelta(days=2),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + c_i,
            revenue_estimate_millions=100.0,
            revenue_actual_millions=100.0 * (1.0 + c_i),
        )
        obs.append(
            HistoricalEventRecord(
                event_id=f"H_{i}",
                ticker="TEST",
                fiscal_quarter=f"Q{i}",
                entry_date=ed,
                exit_date=xd,
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(r_i),
                peer_reports=(rep,),
            )
        )

    closes = [100.0 * math.exp(0.01 * ((-1) ** i)) for i in range(25)]
    closes[-1] = 100.0
    ctx = _make_simple_ctx(
        closes=closes,
        spot=100.0,
        dte=4,
        exit_dte=3,
        straddle_iv=0.60,
        iv30=0.40,
        training_observations=tuple(obs),
    )
    forecast, _ = build_signal_forecast(ctx, p_null=0.40, override_signal_x=2.5)
    assert forecast.nig_mean > 0.0

    units: dict[float, int] = {}
    ce: dict[float, float] = {}
    for gamma in (1.0, 2.0, 3.0):
        cfg = KellyConfig(
            p_null=0.40,
            kelly_fraction=0.25,
            risk_aversion_gamma=gamma,
            n_grid_points=201,
            min_edge_bps=0.0,
        )
        _, evals = KellyStructureOptimizer(cfg).evaluate_all_structures(
            ctx, override_signal_x=2.5
        )
        call_ev = next(e for e in evals if e.structure_name == "long_atm_call")
        assert call_ev.optimal_units > 0
        units[gamma] = call_ev.optimal_units
        ce[gamma] = call_ev.ce_log_wealth_bps
    assert ce[2.0] <= ce[1.0] + 1e-9
    assert ce[3.0] <= ce[2.0] + 1e-9
    assert units[2.0] <= units[1.0]
    assert units[3.0] <= units[2.0]


def test_lazy_exports_continuous_vol_ramp_subprocess_sys_modules_isolation() -> None:
    import subprocess
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    code = (
        "import sys; "
        "import src.strategy.continuous_vol_ramp; "
        "forbidden = ['src.models.nig_peer', 'src.models.ensemble', 'src.sim']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpectedly loaded modules: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
