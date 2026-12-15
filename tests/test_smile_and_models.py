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


def test_ast_isolation_no_src_sim_imports_in_pricing_and_risk() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    target_dirs = [repo_root / "src" / "pricing", repo_root / "src" / "risk"]

    checked_files: list[Path] = []
    for directory in target_dirs:
        assert directory.is_dir(), f"Expected directory {directory}"
        for py_file in sorted(directory.rglob("*.py")):
            checked_files.append(py_file)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not (
                            alias.name == "src.sim" or alias.name.startswith("src.sim.")
                        ), f"Forbidden import {alias.name!r} in {py_file}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not (
                        mod == "src.sim" or mod.startswith("src.sim.")
                    ), f"Forbidden from-import {mod!r} in {py_file}"

    assert len(checked_files) >= 5
