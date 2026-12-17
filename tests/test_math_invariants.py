"""Formal mathematical invariant proofs (1,000 examples each) & counterexample ratchets.

Covers all 23 core mathematical invariants across:
1. ``src/pricing/black_scholes.py`` (parity, bounds, convexity, homogeneity, Greeks/PDE)
2. ``src/pricing/smile_pricer.py`` (quadratic fit/scale invariance, bounds/0-DTE, calendar
   no-arbitrage across contango & backwardation, crush monotonicity)
3. ``src/risk/payoff_engine.py`` (vertex minimum, scaling homogeneity, scale_legs optimality,
   net short call rejection / no free round-trip, max-loss subadditivity)
4. ``src/models/nig_peer.py`` (conjugate identities & Pythagorean SSE, exchangeability,
   monotonic scale widening in |x| & symmetry, peer composite bounds/precedence)
5. ``src/strategy/kelly_optimizer.py`` (martingale centering, No-Trade-Under-Efficiency,
   discrete concavity / binary search / gamma dominance, fixed-structure p_null shrinkage &
   boundary isolation + discrete-switch caveat, defined-risk trade contract)
"""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models.nig_peer import (
    NIGPosterior,
    NIGPrior,
    compute_raw_peer_composite,
    fit_nig_posterior,
    predict_nig_mixture,
)
from src.pricing.black_scholes import BSGreeks, bs_greeks, bs_price
from src.pricing.smile_pricer import (
    IV_CLIP_MAX,
    IV_CLIP_MIN,
    MAX_REL_HALF_SPREAD,
    evaluate_smile_iv,
    fit_entry_smile,
    predict_exit_atm_iv,
    price_exit_option_grid,
)
from src.risk.payoff_engine import (
    audit_structure_risk,
    compute_realized_pnl,
    evaluate_expiry_pnl_vector,
    evaluate_mark_to_market_pnl_grid,
    scale_legs_to_risk_cap,
)
from src.schemas import (
    CONTRACT_MULTIPLIER,
    DailyBar,
    EarningsReport,
    EventContext,
    HistoricalEventRecord,
    OptionLeg,
    OptionQuote,
    OptionType,
    SignalForecast,
)
from src.strategy.kelly_optimizer import (
    KellyConfig,
    KellyStructureOptimizer,
    build_market_null_log_return_grid,
    build_nig_log_return_grid,
    mixture_ce_log_wealth,
)

pytestmark = pytest.mark.slow

_BASE_DATE: date = date(2025, 7, 15)
_DEFAULT_SETTINGS = settings(max_examples=1000, deadline=None, derandomize=True)


def _make_bars(
    spot: float,
    iv30: float,
    *,
    ticker: str = "INV",
    n_bars: int = 26,
    step_log: float = 0.01,
) -> tuple[DailyBar, ...]:
    closes = [spot * math.exp(step_log * (0.5 if i % 2 == 0 else -0.5)) for i in range(n_bars)]
    scale = spot / closes[-1]
    closes = [c * scale for c in closes]
    return tuple(
        DailyBar(
            ticker=ticker,
            trade_date=_BASE_DATE - timedelta(days=n_bars - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )


def _make_fair_bs_ctx(
    *,
    spot: float,
    iv_w: float,
    iv30: float,
    entry_dte: int,
    exit_dte: int,
    rate: float,
    rel_half_spread: float,
    commission_per_contract_dollars: float = 0.65,
    bankroll_dollars: float = 100_000.0,
    max_risk_cap_dollars: float = 5_000.0,
    strike_mults: tuple[float, ...] = (0.80, 0.88, 0.94, 0.98, 1.00, 1.02, 1.06, 1.12, 1.20),
    training_observations: tuple[HistoricalEventRecord, ...] = (),
    peer_reports: tuple[EarningsReport, ...] = (),
) -> EventContext:
    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    exit_date = _BASE_DATE + timedelta(days=entry_dte - exit_dte)
    t_w = entry_dte / 365.0
    strikes = sorted({round(spot * mult, 4) for mult in strike_mults})
    quotes: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, t_w, rate, iv_w, opt))
            hs = mid * rel_half_spread
            bid = max(0.0, mid - hs)
            ask = max(1e-6, bid + 1e-9, mid + hs)
            quotes.append(
                OptionQuote(
                    ticker="INV",
                    quote_date=_BASE_DATE,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=iv_w,
                    underlying_spot_per_share=spot,
                    dte_calendar=entry_dte,
                )
            )
    return EventContext(
        event_id="INV_FAIR_CTX",
        ticker="INV",
        fiscal_quarter="2025Q3",
        report_date=_BASE_DATE,
        report_session="AMC",
        entry_date=_BASE_DATE,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=_make_bars(spot, iv30),
        entry_chain=tuple(quotes),
        peer_reports=peer_reports,
        training_observations=training_observations,
        risk_free_rate_decimal=rate,
        bankroll_dollars=bankroll_dollars,
        max_risk_cap_dollars=max_risk_cap_dollars,
        commission_per_contract_dollars=commission_per_contract_dollars,
    )


def _make_training_records(n: int = 8) -> tuple[HistoricalEventRecord, ...]:
    recs: list[HistoricalEventRecord] = []
    for i in range(n):
        d = _BASE_DATE - timedelta(days=90 * (i + 1))
        sign = 1.0 if i % 2 == 0 else -1.0
        pr = EarningsReport(
            event_id=f"TP_{i}",
            ticker="PEER",
            role="peer_primary",
            fiscal_quarter=f"2023Q{i % 4 + 1}",
            report_date=d - timedelta(days=2),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + 0.08 * sign,
        )
        ret = 0.08 * sign + 0.005 * ((i % 3) - 1)
        recs.append(
            HistoricalEventRecord(
                event_id=f"TH_{i}",
                ticker="INV",
                fiscal_quarter=f"2023Q{i % 4 + 1}",
                entry_date=d,
                exit_date=d + timedelta(days=1),
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(ret),
                peer_reports=(pr,),
            )
        )
    return tuple(recs)


# =============================================================================
# Section A: black_scholes.py (5 Hypothesis invariants + counterexample ratchet)
# =============================================================================


@given(
    spot=st.floats(min_value=0.5, max_value=1000.0, allow_nan=False, allow_infinity=False),
    strike=st.floats(min_value=0.5, max_value=1000.0, allow_nan=False, allow_infinity=False),
    t_years=st.one_of(
        st.floats(min_value=-2.0, max_value=0.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1e-6, max_value=5.0, allow_nan=False, allow_infinity=False),
    ),
    rate=st.floats(min_value=-0.15, max_value=0.20, allow_nan=False, allow_infinity=False),
    sigma=st.one_of(
        st.floats(min_value=-1.0, max_value=0.0, allow_nan=False, allow_infinity=False),
        st.floats(min_value=1e-4, max_value=3.0, allow_nan=False, allow_infinity=False),
    ),
)
@_DEFAULT_SETTINGS
def test_bs_put_call_parity_hypothesis(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> None:
    """Invariant A1: C - P == S - K * exp(-r * max(T, 0)) across live & boundary states."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = float(bs_price(spot, strike, t_years, rate, sigma, "call"))
        p = float(bs_price(spot, strike, t_years, rate, sigma, "put"))

    t_pos = max(t_years, 0.0)
    k_pv = strike * math.exp(-rate * t_pos)
    tol = 1e-11 * max(1.0, spot, k_pv)
    assert math.isclose(c - p, spot - k_pv, rel_tol=0.0, abs_tol=tol)


@given(
    s1=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    s_delta=st.floats(min_value=0.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    k1=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    k_delta=st.floats(min_value=1e-3, max_value=250.0, allow_nan=False, allow_infinity=False),
    t_years=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.10, max_value=0.15, allow_nan=False, allow_infinity=False),
    sig1=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    sig_delta=st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_bs_no_arbitrage_bounds_and_monotonicity_hypothesis(
    s1: float,
    s_delta: float,
    k1: float,
    k_delta: float,
    t_years: float,
    rate: float,
    sig1: float,
    sig_delta: float,
) -> None:
    """Invariant A2: No-arbitrage bounds, call-spread slope <= df, and spot/vol monotonicity."""
    s2 = s1 + s_delta
    k2 = k1 + k_delta
    sig2 = sig1 + sig_delta
    df = math.exp(-rate * max(t_years, 0.0))
    k1_pv = k1 * df

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c_k1 = float(bs_price(s1, k1, t_years, rate, sig1, "call"))
        c_k2 = float(bs_price(s1, k2, t_years, rate, sig1, "call"))
        p_k1 = float(bs_price(s1, k1, t_years, rate, sig1, "put"))
        p_k2 = float(bs_price(s1, k2, t_years, rate, sig1, "put"))
        c_s2 = float(bs_price(s2, k1, t_years, rate, sig1, "call"))
        p_s2 = float(bs_price(s2, k1, t_years, rate, sig1, "put"))
        c_sig2 = float(bs_price(s1, k1, t_years, rate, sig2, "call"))
        p_sig2 = float(bs_price(s1, k1, t_years, rate, sig2, "put"))

    tol = 1e-11 * max(1.0, s2, k2 * df)
    assert max(s1 - k1_pv, 0.0) - tol <= c_k1 <= s1 + tol
    assert max(k1_pv - s1, 0.0) - tol <= p_k1 <= k1_pv + tol

    # Vertical call/put spread slope bounds in [0, exp(-r T^+)]
    assert -tol <= c_k1 - c_k2 <= df * k_delta + tol
    assert -tol <= p_k2 - p_k1 <= df * k_delta + tol

    # Spot and volatility monotonicity
    assert c_s2 >= c_k1 - tol
    assert p_s2 <= p_k1 + tol
    assert c_sig2 >= c_k1 - tol
    assert p_sig2 >= p_k1 - tol


@given(
    spot=st.floats(min_value=5.0, max_value=400.0, allow_nan=False, allow_infinity=False),
    k1=st.floats(min_value=5.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    dk1=st.floats(min_value=0.05, max_value=150.0, allow_nan=False, allow_infinity=False),
    dk2=st.floats(min_value=0.05, max_value=150.0, allow_nan=False, allow_infinity=False),
    t_years=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.10, max_value=0.15, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.0, max_value=2.5, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_bs_strike_and_spot_convexity_hypothesis(
    spot: float,
    k1: float,
    dk1: float,
    dk2: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> None:
    """Invariant A3: Generalized unequal-grid butterfly convexity in both K and S."""
    k2 = k1 + dk1
    k3 = k2 + dk2
    k_vec = np.asarray([k1, k2, k3], dtype=np.float64)
    s_vec = np.asarray([k1, k2, k3], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for opt in ("call", "put"):
            vk = bs_price(spot, k_vec, t_years, rate, sigma, opt)
            vs = bs_price(s_vec, spot, t_years, rate, sigma, opt)
            # Divided difference convexity: dk2*V(x1) - (dk1+dk2)*V(x2) + dk1*V(x3) >= 0
            bfly_k = dk2 * float(vk[0]) - (dk1 + dk2) * float(vk[1]) + dk1 * float(vk[2])
            bfly_s = dk2 * float(vs[0]) - (dk1 + dk2) * float(vs[1]) + dk1 * float(vs[2])
            tol = 1e-10 * (dk1 + dk2) * max(1.0, spot, k3)
            assert bfly_k >= -tol
            assert bfly_s >= -tol


@given(
    spot=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    strike=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    lam=st.floats(min_value=0.1, max_value=20.0, allow_nan=False, allow_infinity=False),
    t_years=st.floats(min_value=1e-4, max_value=3.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.10, max_value=0.15, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.05, max_value=2.5, allow_nan=False, allow_infinity=False),
    opt=st.sampled_from(("call", "put")),
)
@_DEFAULT_SETTINGS
def test_bs_positive_homogeneity_hypothesis(
    spot: float,
    strike: float,
    lam: float,
    t_years: float,
    rate: float,
    sigma: float,
    opt: OptionType,
) -> None:
    """Invariant A4: Degree-1 homogeneity of price/vega, degree-0 delta, degree-(-1) gamma."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        g1: BSGreeks = bs_greeks(spot, strike, t_years, rate, sigma, opt)
        g2: BSGreeks = bs_greeks(lam * spot, lam * strike, t_years, rate, sigma, opt)

    assert math.isclose(float(g2.price), lam * float(g1.price), rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(float(g2.vega), lam * float(g1.vega), rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(
        float(g2.theta_per_year), lam * float(g1.theta_per_year), rel_tol=1e-11, abs_tol=1e-11
    )
    assert math.isclose(float(g2.delta), float(g1.delta), rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(float(g2.gamma), float(g1.gamma) / lam, rel_tol=1e-11, abs_tol=1e-11)


@given(
    spot=st.floats(min_value=5.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    strike=st.floats(min_value=5.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    t_years=st.floats(min_value=1e-3, max_value=3.0, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.10, max_value=0.15, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.05, max_value=2.5, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_bs_greek_identities_and_pde_hypothesis(
    spot: float,
    strike: float,
    t_years: float,
    rate: float,
    sigma: float,
) -> None:
    """Invariant A5: Greek parity identities and exact Black-Scholes PDE residual == 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        gc = bs_greeks(spot, strike, t_years, rate, sigma, "call")
        gp = bs_greeks(spot, strike, t_years, rate, sigma, "put")

    dc, dp = float(gc.delta), float(gp.delta)
    gmc, gmp = float(gc.gamma), float(gp.gamma)
    vc, vp = float(gc.vega), float(gp.vega)
    tc, tp = float(gc.theta_per_year), float(gp.theta_per_year)
    pc, pp = float(gc.price), float(gp.price)

    assert math.isclose(dc - dp, 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert gmc >= 0.0 and math.isclose(gmc, gmp, rel_tol=1e-12, abs_tol=1e-12)
    assert vc >= 0.0 and math.isclose(vc, vp, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        tc - tp,
        -rate * strike * math.exp(-rate * t_years),
        rel_tol=1e-11,
        abs_tol=1e-11,
    )

    pde_c = tc + rate * spot * dc + 0.5 * (sigma**2) * (spot**2) * gmc - rate * pc
    pde_p = tp + rate * spot * dp + 0.5 * (sigma**2) * (spot**2) * gmp - rate * pp
    pde_scale = max(1.0, abs(tc), abs(tp), abs(rate) * spot, (sigma**2) * (spot**2) * gmc)
    assert abs(pde_c) <= 1e-10 * pde_scale
    assert abs(pde_p) <= 1e-10 * pde_scale


def test_bs_counterexample_regressions() -> None:
    """Counterexample #1 regressions: finite subnormal gamma & explicit discount overflow guard."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        g_tiny = bs_greeks(1e-180, 1e-180, 1.0, 0.0, 1e-140, "call")
        assert np.all(np.isfinite(g_tiny.gamma)) and float(g_tiny.gamma) == 0.0
        with pytest.raises(ValueError, match="discount-factor overflow"):
            bs_price(100.0, 100.0, 100.0, -10.0, 0.2, "call")
        with pytest.raises(ValueError, match="discount-factor overflow"):
            bs_greeks(100.0, 100.0, 100.0, -10.0, 0.2, "put")


# =============================================================================
# Section B: smile_pricer.py (4 Hypothesis invariants)
# =============================================================================


@given(
    spot=st.floats(min_value=15.0, max_value=400.0, allow_nan=False, allow_infinity=False),
    iv0=st.floats(min_value=0.15, max_value=2.0, allow_nan=False, allow_infinity=False),
    skew_a=st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    curv_b=st.floats(min_value=-2.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=20),
    exit_dte=st.integers(min_value=1, max_value=20),
    iv30=st.floats(min_value=0.10, max_value=2.0, allow_nan=False, allow_infinity=False),
    lam=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_smile_exact_quadratic_recovery_and_scale_invariance_hypothesis(
    spot: float,
    iv0: float,
    skew_a: float,
    curv_b: float,
    entry_dte: int,
    exit_dte: int,
    iv30: float,
    lam: float,
) -> None:
    """Invariants B1 & B2: Exact OLS quadratic recovery & positive numeraire scale invariance."""
    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    mults = (0.85, 0.92, 1.0, 1.08, 1.15)
    quotes: list[OptionQuote] = []
    quotes_scaled: list[OptionQuote] = []
    for m in mults:
        k = spot * m
        log_m = math.log(m)
        iv = iv0 * (1.0 + skew_a * log_m + curv_b * log_m * log_m)
        assert IV_CLIP_MIN < iv < IV_CLIP_MAX
        mid = max(0.05, 0.05 * spot)
        hs = 0.02 * mid
        quotes.append(
            OptionQuote(
                "SM",
                _BASE_DATE,
                exp_date,
                "entry",
                "call",
                k,
                mid - hs,
                mid + hs,
                iv,
                spot,
                entry_dte,
            )
        )
        quotes_scaled.append(
            OptionQuote(
                "SM",
                _BASE_DATE,
                exp_date,
                "entry",
                "call",
                lam * k,
                lam * (mid - hs),
                lam * (mid + hs),
                iv,
                lam * spot,
                entry_dte,
            )
        )

    m1 = fit_entry_smile(quotes, spot, iv30)
    m2 = fit_entry_smile(quotes_scaled, lam * spot, iv30)

    assert m1.fit_degree == 2 and m2.fit_degree == 2
    assert math.isclose(m1.iv0_entry_decimal, iv0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.skew_rel_a, skew_a, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.curv_rel_b, curv_b, rel_tol=1e-9, abs_tol=1e-9)

    assert math.isclose(m1.iv0_entry_decimal, m2.iv0_entry_decimal, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.skew_rel_a, m2.skew_rel_a, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(m1.curv_rel_b, m2.curv_rel_b, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(
        m1.near_atm_rel_half_spread, m2.near_atm_rel_half_spread, rel_tol=1e-9, abs_tol=1e-9
    )

    test_spots = np.asarray([0.85 * spot, spot, 1.15 * spot], dtype=np.float64)
    xdte = min(exit_dte, entry_dte)
    b1, a1, mid1 = price_exit_option_grid(m1, "call", 1.05 * spot, test_spots, xdte, 0.04)
    b2, a2, mid2 = price_exit_option_grid(
        m2, "call", lam * 1.05 * spot, lam * test_spots, xdte, 0.04
    )
    np.testing.assert_allclose(mid2, lam * mid1, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(b2, lam * b1, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(a2, lam * a1, rtol=1e-9, atol=1e-9)


@given(
    spot=st.floats(min_value=5.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    strike_mults=st.lists(
        st.floats(min_value=0.6, max_value=1.6, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
        unique=True,
    ),
    ivs=st.lists(
        st.floats(min_value=0.005, max_value=7.0, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=6,
    ),
    rel_hs=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.01, max_value=6.0, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=0, max_value=35),
    exit_dte=st.integers(min_value=0, max_value=15),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    opt=st.sampled_from(("call", "put")),
)
@_DEFAULT_SETTINGS
def test_smile_bounds_quote_ordering_and_zero_dte_settlement_hypothesis(
    spot: float,
    strike_mults: list[float],
    ivs: list[float],
    rel_hs: float,
    iv30: float,
    entry_dte: int,
    exit_dte: int,
    crush: float,
    opt: OptionType,
) -> None:
    """Invariant B3: Clipped IV/spread bounds, exit bid <= mid <= ask, and exact 0-DTE intrinsic."""
    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    strikes = sorted({round(spot * m, 6) for m in strike_mults})
    quotes = [
        OptionQuote(
            "SM",
            _BASE_DATE,
            exp_date,
            "entry",
            opt,
            k,
            max(0.0, 2.0 * (1.0 - rel_hs)),
            max(1e-6, 2.0 * (1.0 + rel_hs)),
            ivs[i % len(ivs)],
            spot,
            entry_dte,
        )
        for i, k in enumerate(strikes)
    ]
    model = fit_entry_smile(quotes, spot, iv30)
    assert IV_CLIP_MIN <= model.iv0_entry_decimal <= IV_CLIP_MAX
    assert IV_CLIP_MIN <= model.implied_diffusive_iv_decimal <= IV_CLIP_MAX
    assert 0.0 <= model.near_atm_rel_half_spread <= MAX_REL_HALF_SPREAD

    exit_spots = np.asarray([0.5 * spot, spot, 1.5 * spot], dtype=np.float64)
    k_eval = strikes[0]
    iv_eval = evaluate_smile_iv(
        model.iv0_entry_decimal, model.skew_rel_a, model.curv_rel_b, k_eval, exit_spots
    )
    assert np.all((iv_eval >= IV_CLIP_MIN) & (iv_eval <= IV_CLIP_MAX))

    bid, ask, mid = price_exit_option_grid(
        model, opt, k_eval, exit_spots, exit_dte, 0.04, term_structure_crush_ratio=crush
    )
    assert np.all(bid >= 0.0)
    assert np.all(bid <= mid + 1e-12)
    assert np.all(mid <= ask + 1e-12)

    if exit_dte == 0:
        expected_intr = bs_price(exit_spots, k_eval, 0.0, 0.04, 0.0, opt)
        np.testing.assert_allclose(bid, expected_intr, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ask, expected_intr, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(mid, expected_intr, rtol=1e-12, atol=1e-12)


@given(
    spot=st.floats(min_value=20.0, max_value=400.0, allow_nan=False, allow_infinity=False),
    iv_w=st.floats(min_value=0.05, max_value=3.5, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.05, max_value=3.5, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=29),
    frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_smile_no_calendar_arbitrage_variance_conservation_hypothesis(
    spot: float,
    iv_w: float,
    iv30: float,
    entry_dte: int,
    frac: float,
    crush: float,
) -> None:
    """Invariant B4: Diffusive IV <= weekly IV and exit variance <= entry variance."""
    exit_dte = int(math.floor(frac * entry_dte))
    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    quotes = [
        OptionQuote(
            "CAL", _BASE_DATE, exp_date, "entry", "call", spot, 1.0, 1.1, iv_w, spot, entry_dte
        ),
        OptionQuote(
            "CAL", _BASE_DATE, exp_date, "entry", "put", spot, 1.0, 1.1, iv_w, spot, entry_dte
        ),
    ]
    model = fit_entry_smile(quotes, spot, iv30)
    assert model.implied_diffusive_iv_decimal <= model.iv0_entry_decimal + 1e-12

    var_w = (model.iv0_entry_decimal**2) * (entry_dte / 365.0)
    iv_ex = predict_exit_atm_iv(model, exit_dte, term_structure_crush_ratio=crush)
    var_ex = (iv_ex**2) * (exit_dte / 365.0)
    assert 0.0 <= var_ex <= var_w + 1e-12


@given(
    iv0=st.floats(min_value=0.10, max_value=3.0, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=2, max_value=20),
    exit_dte=st.integers(min_value=1, max_value=19),
    c1=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    dc=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_smile_exit_iv_monotonic_in_crush_ratio_hypothesis(
    iv0: float,
    iv30: float,
    entry_dte: int,
    exit_dte: int,
    c1: float,
    dc: float,
) -> None:
    """Invariant B5: Predicted exit ATM IV is monotonically non-increasing in crush ratio."""
    c2 = min(1.0, c1 + dc)
    xdte = min(exit_dte, entry_dte - 1)
    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    quotes = [
        OptionQuote(
            "CR", _BASE_DATE, exp_date, "entry", "call", 100.0, 2.0, 2.1, iv0, 100.0, entry_dte
        )
    ]
    model = fit_entry_smile(quotes, 100.0, iv30)
    iv_c1 = predict_exit_atm_iv(model, xdte, term_structure_crush_ratio=c1)
    iv_c2 = predict_exit_atm_iv(model, xdte, term_structure_crush_ratio=c2)
    iv_full = predict_exit_atm_iv(model, xdte, term_structure_crush_ratio=1.0)
    assert iv_c1 >= iv_c2 - 1e-12
    assert math.isclose(
        iv_full,
        float(np.clip(model.implied_diffusive_iv_decimal, IV_CLIP_MIN, IV_CLIP_MAX)),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


# =============================================================================
# Section C: payoff_engine.py (5 Hypothesis invariants)
# =============================================================================


@st.composite
def _defined_risk_legs_strategy(draw: st.DrawFn) -> tuple[OptionLeg, ...]:
    exp_date = date(2025, 7, 18)
    n_legs = draw(st.integers(min_value=1, max_value=5))
    opts_pool: list[tuple[OptionType, float]] = draw(
        st.lists(
            st.tuples(
                st.sampled_from(("call", "put")),
                st.floats(min_value=5.0, max_value=300.0, allow_nan=False, allow_infinity=False),
            ),
            min_size=n_legs,
            max_size=n_legs,
            unique=True,
        )
    )
    contracts_list: list[int] = [
        draw(st.sampled_from((-5, -3, -2, -1, 1, 2, 3, 5))) for _ in range(n_legs)
    ]
    legs: list[OptionLeg] = []
    for (opt, strike), contracts in zip(opts_pool, contracts_list, strict=True):
        bid = draw(st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False))
        spread = draw(
            st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False)
        )
        ask = max(1e-4, bid + spread)
        legs.append(
            OptionLeg(
                option_type=opt,
                strike_per_share=strike,
                expiration_date=exp_date,
                contracts=contracts,
                entry_bid_per_share=bid,
                entry_ask_per_share=ask,
            )
        )
    remaining_nc = sum(leg.contracts for leg in legs if leg.option_type == "call")
    if remaining_nc < 0:
        max_k = max(leg.strike_per_share for leg in legs) + 10.0
        legs.append(
            OptionLeg(
                option_type="call",
                strike_per_share=max_k,
                expiration_date=exp_date,
                contracts=-remaining_nc,
                entry_bid_per_share=0.5,
                entry_ask_per_share=0.6,
            )
        )
    return tuple(legs)


@given(
    legs=_defined_risk_legs_strategy(),
    fee=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_payoff_vertex_minimum_theorem_hypothesis(
    legs: tuple[OptionLeg, ...],
    fee: float,
) -> None:
    """Invariant C1: Exact piecewise-linear vertex minimum equals global infimum over S >= 0."""
    res = audit_structure_risk(
        legs, max_risk_cap_dollars=1e12, commission_per_contract_dollars=fee, strict=True
    )
    verts = list(res.vertex_spots)
    probe_spots: list[float] = list(verts)
    for a, b in zip(verts[:-1], verts[1:], strict=True):
        probe_spots.extend([0.5 * (a + b), 0.25 * a + 0.75 * b])
    max_v = max(verts)
    probe_spots.extend([max_v + 10.0, 2.0 * max_v + 50.0, 10.0 * max_v + 500.0])

    pnls = evaluate_expiry_pnl_vector(
        legs, np.asarray(probe_spots, dtype=np.float64), commission_per_contract_dollars=fee
    )
    dense_min = float(np.min(pnls))
    assert math.isclose(res.min_expiry_pnl_dollars, dense_min, rel_tol=1e-9, abs_tol=1e-8)
    assert math.isclose(
        res.analytical_max_loss_dollars,
        max(0.0, -res.min_expiry_pnl_dollars),
        rel_tol=1e-9,
        abs_tol=1e-8,
    )


@given(
    legs=_defined_risk_legs_strategy(),
    q=st.integers(min_value=1, max_value=50),
    fee=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    spot_exit=st.floats(min_value=0.0, max_value=400.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_payoff_integer_scaling_homogeneity_hypothesis(
    legs: tuple[OptionLeg, ...],
    q: int,
    fee: float,
    spot_exit: float,
) -> None:
    """Invariant C2: Integer contract scaling scales all P/L & risk linear functionals by q."""
    scaled = tuple(replace(leg, contracts=leg.contracts * q) for leg in legs)
    r1 = audit_structure_risk(
        legs, max_risk_cap_dollars=1e12, commission_per_contract_dollars=fee, strict=True
    )
    rq = audit_structure_risk(
        scaled, max_risk_cap_dollars=1e12, commission_per_contract_dollars=fee, strict=True
    )

    assert rq.net_call_contracts == q * r1.net_call_contracts
    assert rq.total_contracts == q * r1.total_contracts
    assert math.isclose(
        rq.entry_debit_dollars, q * r1.entry_debit_dollars, rel_tol=1e-9, abs_tol=1e-8
    )
    assert math.isclose(
        rq.round_trip_commission_dollars,
        q * r1.round_trip_commission_dollars,
        rel_tol=1e-9,
        abs_tol=1e-8,
    )
    assert math.isclose(
        rq.min_expiry_pnl_dollars, q * r1.min_expiry_pnl_dollars, rel_tol=1e-9, abs_tol=1e-8
    )
    assert math.isclose(
        rq.analytical_max_loss_dollars,
        q * r1.analytical_max_loss_dollars,
        rel_tol=1e-9,
        abs_tol=1e-8,
    )
    assert rq.worst_vertex_spot_per_share in rq.vertex_spots
    at_worst_scaled = evaluate_expiry_pnl_vector(
        scaled,
        np.asarray([r1.worst_vertex_spot_per_share], dtype=np.float64),
        commission_per_contract_dollars=fee,
    )
    assert math.isclose(
        float(at_worst_scaled[0]), rq.min_expiry_pnl_dollars, rel_tol=1e-9, abs_tol=1e-8
    )

    s_vec = np.asarray([0.0, spot_exit, spot_exit + 50.0], dtype=np.float64)
    p1 = evaluate_expiry_pnl_vector(legs, s_vec, commission_per_contract_dollars=fee)
    pq = evaluate_expiry_pnl_vector(scaled, s_vec, commission_per_contract_dollars=fee)
    np.testing.assert_allclose(pq, q * p1, rtol=1e-9, atol=1e-8)

    exit_bids = np.asarray(
        [
            [
                max(
                    0.0,
                    (spot_exit - leg.strike_per_share)
                    if leg.option_type == "call"
                    else (leg.strike_per_share - spot_exit),
                )
            ]
            for leg in legs
        ],
        dtype=np.float64,
    )
    exit_asks = exit_bids + 0.10
    m1 = evaluate_mark_to_market_pnl_grid(
        legs, exit_bids, exit_asks, commission_per_contract_dollars=fee
    )
    mq = evaluate_mark_to_market_pnl_grid(
        scaled, exit_bids, exit_asks, commission_per_contract_dollars=fee
    )
    np.testing.assert_allclose(mq, q * m1, rtol=1e-9, atol=1e-8)

    exit_chain = tuple(
        OptionQuote(
            "SC",
            leg.expiration_date,
            leg.expiration_date,
            "exit",
            leg.option_type,
            leg.strike_per_share,
            float(exit_bids[idx, 0]),
            float(exit_asks[idx, 0]),
            0.30,
            max(1.0, spot_exit),
            0,
        )
        for idx, leg in enumerate(legs)
    )
    c1 = compute_realized_pnl(legs, exit_chain, commission_per_contract_dollars=fee)
    cq = compute_realized_pnl(scaled, exit_chain, commission_per_contract_dollars=fee)
    assert math.isclose(cq.net_pnl_dollars, q * c1.net_pnl_dollars, rel_tol=1e-9, abs_tol=1e-8)


@given(
    legs=_defined_risk_legs_strategy(),
    cap1=st.floats(min_value=50.0, max_value=20_000.0, allow_nan=False, allow_infinity=False),
    dcap=st.floats(min_value=0.0, max_value=20_000.0, allow_nan=False, allow_infinity=False),
    fee1=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    dfee=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_payoff_scale_legs_optimality_and_monotonicity_hypothesis(
    legs: tuple[OptionLeg, ...],
    cap1: float,
    dcap: float,
    fee1: float,
    dfee: float,
) -> None:
    """Invariant C3: scale_legs_to_risk_cap finds exact supremum q* & monotone in (cap, -fee)."""
    cap2 = cap1 + dcap
    fee2 = fee1 + dfee
    q1 = scale_legs_to_risk_cap(
        legs, max_risk_cap_dollars=cap1, commission_per_contract_dollars=fee1
    )
    q_more_cap = scale_legs_to_risk_cap(
        legs, max_risk_cap_dollars=cap2, commission_per_contract_dollars=fee1
    )
    q_more_fee = scale_legs_to_risk_cap(
        legs, max_risk_cap_dollars=cap1, commission_per_contract_dollars=fee2
    )

    if q1 > 0:
        scaled_q1 = tuple(replace(leg, contracts=leg.contracts * q1) for leg in legs)
        assert audit_structure_risk(
            scaled_q1, max_risk_cap_dollars=cap1, commission_per_contract_dollars=fee1, strict=False
        ).accepted

    max_feasible = 10**9 // max(abs(leg.contracts) for leg in legs)
    if q1 < max_feasible:
        scaled_next = tuple(replace(leg, contracts=leg.contracts * (q1 + 1)) for leg in legs)
        assert not audit_structure_risk(
            scaled_next,
            max_risk_cap_dollars=cap1,
            commission_per_contract_dollars=fee1,
            strict=False,
        ).accepted

    assert q_more_cap >= q1
    assert q1 >= q_more_fee


@given(
    legs=_defined_risk_legs_strategy(),
    short_extra=st.integers(min_value=1, max_value=5),
    fee=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    spot_exit=st.floats(min_value=0.5, max_value=400.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_payoff_net_short_calls_rejected_and_no_free_round_trip_hypothesis(
    legs: tuple[OptionLeg, ...],
    short_extra: int,
    fee: float,
    spot_exit: float,
) -> None:
    """Invariant C4: net_calls < 0 rejected, zero free round-trip, and 0-DTE engine consistency."""
    # Net short call rejection check
    net_calls = sum(leg.contracts for leg in legs if leg.option_type == "call")
    bad_strike = max(leg.strike_per_share for leg in legs) + 25.0
    bad_leg = OptionLeg(
        "call", bad_strike, legs[0].expiration_date, -(net_calls + short_extra), 0.5, 0.6
    )
    bad_struct = legs + (bad_leg,)
    assert not audit_structure_risk(bad_struct, max_risk_cap_dollars=1e12, strict=False).accepted
    assert scale_legs_to_risk_cap(bad_struct, max_risk_cap_dollars=1e12) == 0
    with pytest.raises(ValueError, match="net short calls"):
        audit_structure_risk(bad_struct, max_risk_cap_dollars=1e12, strict=True)

    # Identical entry/exit quotes -> round trip loses exact spread + fees <= 0
    same_exit = tuple(
        OptionQuote(
            "RT",
            leg.expiration_date - timedelta(days=1),
            leg.expiration_date,
            "exit",
            leg.option_type,
            leg.strike_per_share,
            leg.entry_bid_per_share,
            leg.entry_ask_per_share,
            0.30,
            100.0,
            1,
        )
        for leg in legs
    )
    rt = compute_realized_pnl(legs, same_exit, commission_per_contract_dollars=fee)
    expected_spread_drag = sum(
        abs(leg.contracts)
        * CONTRACT_MULTIPLIER
        * (leg.entry_ask_per_share - leg.entry_bid_per_share)
        for leg in legs
    )
    expected_net = -expected_spread_drag - rt.round_trip_commission_dollars
    assert rt.net_pnl_dollars <= 1e-9
    assert math.isclose(rt.net_pnl_dollars, expected_net, rel_tol=1e-9, abs_tol=1e-8)

    # 0-DTE consistency across expiry, MTM, and realized P/L
    intr_vals = np.asarray(
        [
            [
                max(0.0, spot_exit - leg.strike_per_share)
                if leg.option_type == "call"
                else max(0.0, leg.strike_per_share - spot_exit)
            ]
            for leg in legs
        ],
        dtype=np.float64,
    )
    zero_dte_chain = tuple(
        OptionQuote(
            "ZD",
            legs[idx].expiration_date,
            legs[idx].expiration_date,
            "exit",
            legs[idx].option_type,
            legs[idx].strike_per_share,
            float(intr_vals[idx, 0]),
            float(intr_vals[idx, 0]),
            0.0,
            spot_exit,
            0,
        )
        for idx in range(len(legs))
    )
    exp_vec = evaluate_expiry_pnl_vector(
        legs, np.asarray([spot_exit]), commission_per_contract_dollars=fee
    )
    mtm_vec = evaluate_mark_to_market_pnl_grid(
        legs, intr_vals, intr_vals, commission_per_contract_dollars=fee
    )
    realized = compute_realized_pnl(legs, zero_dte_chain, commission_per_contract_dollars=fee)
    assert math.isclose(realized.net_pnl_dollars, float(exp_vec[0]), rel_tol=1e-9, abs_tol=1e-8)
    assert math.isclose(realized.net_pnl_dollars, float(mtm_vec[0]), rel_tol=1e-9, abs_tol=1e-8)


@given(
    legs_a=_defined_risk_legs_strategy(),
    legs_b=_defined_risk_legs_strategy(),
    fee=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_payoff_max_loss_subadditivity_hypothesis(
    legs_a: tuple[OptionLeg, ...],
    legs_b: tuple[OptionLeg, ...],
    fee: float,
) -> None:
    """Invariant C5: Disjoint same-expiration combination has MaxLoss(A U B) <= Max(A) + Max(B)."""
    # Exact power-of-2 strike scaling keeps float64 strikes 100% disjoint without ULP merge
    max_a = max(leg.strike_per_share for leg in legs_a)
    min_b = min(leg.strike_per_share for leg in legs_b)
    scale_b = float(2 ** math.ceil(math.log2(max_a / min_b + 2.0)))
    legs_b_shifted = tuple(
        replace(leg, strike_per_share=leg.strike_per_share * scale_b) for leg in legs_b
    )
    ra = audit_structure_risk(
        legs_a, max_risk_cap_dollars=1e12, commission_per_contract_dollars=fee, strict=True
    )
    rb = audit_structure_risk(
        legs_b_shifted, max_risk_cap_dollars=1e12, commission_per_contract_dollars=fee, strict=True
    )
    rab = audit_structure_risk(
        legs_a + legs_b_shifted,
        max_risk_cap_dollars=1e12,
        commission_per_contract_dollars=fee,
        strict=True,
    )
    assert (
        rab.analytical_max_loss_dollars
        <= ra.analytical_max_loss_dollars + rb.analytical_max_loss_dollars + 1e-8
    )


# =============================================================================
# Section D: nig_peer.py (4 Hypothesis invariants + counterexample ratchet)
# =============================================================================


@st.composite
def _historical_records_strategy(
    draw: st.DrawFn,
    *,
    min_size: int = 0,
    max_size: int = 12,
) -> tuple[HistoricalEventRecord, ...]:
    n = draw(st.integers(min_value=min_size, max_value=max_size))
    recs: list[HistoricalEventRecord] = []
    for i in range(n):
        d = date(2021, 1, 10) + timedelta(days=90 * i)
        surp = draw(
            st.floats(min_value=-0.50, max_value=0.50, allow_nan=False, allow_infinity=False)
        )
        ret = draw(
            st.floats(min_value=-0.40, max_value=0.40, allow_nan=False, allow_infinity=False)
        )
        rep = EarningsReport(
            event_id=f"NHP_{i}",
            ticker="PEER",
            role="peer_primary",
            fiscal_quarter=f"2021Q{i % 4 + 1}",
            report_date=d - timedelta(days=2),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + surp,
        )
        recs.append(
            HistoricalEventRecord(
                event_id=f"NHH_{i}",
                ticker="INV",
                fiscal_quarter=f"2021Q{i % 4 + 1}",
                entry_date=d,
                exit_date=d + timedelta(days=1),
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(ret),
                peer_reports=(rep,),
            )
        )
    return tuple(recs)


@given(
    recs=_historical_records_strategy(min_size=1, max_size=12),
    beta0=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    kappa0=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
    nu0=st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    s0=st.floats(min_value=0.01, max_value=0.5, allow_nan=False, allow_infinity=False),
    comp_prior=st.floats(min_value=0.01, max_value=0.5, allow_nan=False, allow_infinity=False),
    comp_nu0=st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_nig_conjugate_identities_and_zero_prior_dominance_hypothesis(
    recs: tuple[HistoricalEventRecord, ...],
    beta0: float,
    kappa0: float,
    nu0: float,
    s0: float,
    comp_prior: float,
    comp_nu0: float,
) -> None:
    """Invariant D1: Exact conjugate update, shrinkage, Pythagorean SSE & s_n <= null_scale."""
    prior = NIGPrior(
        beta0=beta0,
        kappa0=kappa0,
        nu0=nu0,
        s0=s0,
        composite_scale_prior=comp_prior,
        composite_scale_nu0=comp_nu0,
    )
    post = fit_nig_posterior(recs, prior)
    c_vals = [compute_raw_peer_composite(obs.peer_reports) for obs in recs]
    r_vals = [obs.realized_log_return for obs in recs]
    x_vals = [c / post.composite_rms_scale for c in c_vals]

    sum_x2 = sum(x * x for x in x_vals)
    sum_xr = sum(x * r for x, r in zip(x_vals, r_vals, strict=True))
    sum_r2 = sum(r * r for r in r_vals)

    assert post.n_obs == len(recs)
    assert math.isclose(post.kappa_n, kappa0 + sum_x2, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(post.nu_n, nu0 + len(recs), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(post.null_df, post.nu_n, rel_tol=1e-12, abs_tol=1e-12)

    if sum_x2 > 1e-15:
        beta_ols = sum_xr / sum_x2
        lo_b, hi_b = min(beta0, beta_ols), max(beta0, beta_ols)
        assert lo_b - 1e-12 <= post.beta_n <= hi_b + 1e-12

    # Pythagorean identity: nu_n*s_n^2 = nu0*s0^2 + sum(r^2) + kappa0*beta0^2 - kappa_n*beta_n^2
    sse_direct = post.nu_n * (post.s_n**2)
    sse_algebraic = (
        nu0 * (s0**2) + sum_r2 + kappa0 * (beta0**2) - post.kappa_n * (post.beta_n**2)
    )
    assert math.isclose(sse_direct, sse_algebraic, rel_tol=1e-10, abs_tol=1e-10)

    # Zero-prior scale dominance: when beta0 == 0, s_n <= null_scale always
    prior_zero = replace(prior, beta0=0.0)
    post_zero = fit_nig_posterior(recs, prior_zero)
    assert post_zero.s_n <= post_zero.null_scale + 1e-12


@given(
    recs=_historical_records_strategy(min_size=0, max_size=12),
    perm_seed=st.integers(min_value=0, max_value=100_000),
    beta0=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    kappa0=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
    nu0=st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    s0=st.floats(min_value=0.01, max_value=0.5, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_nig_exchangeability_and_empty_prior_recovery_hypothesis(
    recs: tuple[HistoricalEventRecord, ...],
    perm_seed: int,
    beta0: float,
    kappa0: float,
    nu0: float,
    s0: float,
) -> None:
    """Invariant D2: Posterior is permutation-invariant (exchangeable) and recovers prior at n=0."""
    prior = NIGPrior(beta0=beta0, kappa0=kappa0, nu0=nu0, s0=s0)
    post_empty = fit_nig_posterior((), prior)
    assert post_empty.beta_n == beta0
    assert post_empty.kappa_n == kappa0
    assert post_empty.nu_n == nu0
    assert post_empty.s_n == s0
    assert post_empty.null_scale == s0
    assert post_empty.null_df == nu0
    assert post_empty.composite_rms_scale == prior.composite_scale_prior

    rng = np.random.default_rng(perm_seed)
    idx = rng.permutation(len(recs)) if recs else np.arange(0)
    recs_perm = tuple(recs[int(i)] for i in idx)
    p1 = fit_nig_posterior(recs, prior)
    p2 = fit_nig_posterior(recs_perm, prior)
    for attr in (
        "beta_n",
        "kappa_n",
        "nu_n",
        "s_n",
        "null_scale",
        "null_df",
        "composite_rms_scale",
    ):
        assert math.isclose(getattr(p1, attr), getattr(p2, attr), rel_tol=1e-12, abs_tol=1e-12)


@given(
    beta_n=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    kappa_n=st.floats(min_value=0.5, max_value=50.0, allow_nan=False, allow_infinity=False),
    nu_n=st.floats(min_value=2.5, max_value=50.0, allow_nan=False, allow_infinity=False),
    s_n=st.floats(min_value=0.01, max_value=0.5, allow_nan=False, allow_infinity=False),
    x1=st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    dx=st.floats(min_value=1e-4, max_value=1e150, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_nig_monotonic_scale_widening_and_symmetry_hypothesis(
    beta_n: float,
    kappa_n: float,
    nu_n: float,
    s_n: float,
    x1: float,
    dx: float,
) -> None:
    """Invariant D3: Symmetric scale, odd mean, strictly widening scale in |x| up to 1e150+."""
    x2 = x1 + dx
    post = NIGPosterior(
        n_obs=5,
        beta_n=beta_n,
        kappa_n=kappa_n,
        nu_n=nu_n,
        s_n=s_n,
        null_scale=max(s_n, 0.05),
        null_df=nu_n,
        composite_rms_scale=0.05,
    )
    pos1 = predict_nig_mixture(post, (), override_signal_x=x1)
    neg1 = predict_nig_mixture(post, (), override_signal_x=-x1)
    pos2 = predict_nig_mixture(post, (), override_signal_x=x2)

    assert math.isfinite(pos1.nig_scale) and math.isfinite(pos2.nig_scale)
    assert math.isfinite(pos1.nig_mean) and math.isfinite(pos2.nig_mean)
    assert pos1.nig_scale == neg1.nig_scale
    assert pos1.nig_mean == -neg1.nig_mean
    assert pos2.nig_scale >= pos1.nig_scale
    if (x2 * x2 - x1 * x1) / kappa_n > 1e-10 * max(1.0, (x1 * x1) / kappa_n):
        assert pos2.nig_scale > pos1.nig_scale


@given(
    n_prim=st.integers(min_value=1, max_value=4),
    n_sec=st.integers(min_value=0, max_value=3),
    eps_vals=st.lists(
        st.floats(min_value=-0.8, max_value=0.8, allow_nan=False, allow_infinity=False),
        min_size=7,
        max_size=7,
    ),
    sec_noise=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@_DEFAULT_SETTINGS
def test_peer_composite_bounds_precedence_and_order_invariance_hypothesis(
    n_prim: int,
    n_sec: int,
    eps_vals: list[float],
    sec_noise: float,
    seed: int,
) -> None:
    """Invariant D4: Composite bounds, peer_primary precedence & permutation invariance."""
    primaries = [
        EarningsReport(
            event_id=f"PR_{i}",
            ticker=f"P{i}",
            role="peer_primary",
            fiscal_quarter="2025Q2",
            report_date=_BASE_DATE - timedelta(days=i + 1),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + eps_vals[i],
        )
        for i in range(n_prim)
    ]
    secondaries = [
        EarningsReport(
            event_id=f"SC_{j}",
            ticker=f"S{j}",
            role="peer_secondary",
            fiscal_quarter="2025Q2",
            report_date=_BASE_DATE - timedelta(days=j + 1),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.0 + sec_noise + j,
        )
        for j in range(n_sec)
    ]

    c_prim = compute_raw_peer_composite(primaries)
    c_both = compute_raw_peer_composite(primaries + secondaries)
    lo = min(eps_vals[:n_prim])
    hi = max(eps_vals[:n_prim])
    assert lo - 1e-12 <= c_prim <= hi + 1e-12
    assert c_both == c_prim

    rng = np.random.default_rng(seed)
    combined = primaries + secondaries
    shuffled = [combined[int(i)] for i in rng.permutation(len(combined))]
    assert math.isclose(compute_raw_peer_composite(shuffled), c_prim, rel_tol=1e-12, abs_tol=1e-12)


# =============================================================================
# Section E: kelly_optimizer.py (5 Hypothesis invariants + counterexample ratchets)
# =============================================================================


@given(
    nig_mean=st.floats(min_value=-0.30, max_value=0.30, allow_nan=False, allow_infinity=False),
    nig_scale=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
    nig_df=st.floats(min_value=2.1, max_value=30.0, allow_nan=False, allow_infinity=False),
    iv_w=st.floats(min_value=0.10, max_value=3.0, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.10, max_value=3.0, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=20),
    exit_frac=st.floats(min_value=0.0, max_value=0.99, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.05, max_value=0.12, allow_nan=False, allow_infinity=False),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    m=st.sampled_from((21, 51, 201)),
)
@_DEFAULT_SETTINGS
def test_kelly_martingale_centering_null_and_nig_hypothesis(
    nig_mean: float,
    nig_scale: float,
    nig_df: float,
    iv_w: float,
    iv30: float,
    entry_dte: int,
    exit_frac: float,
    rate: float,
    crush: float,
    m: int,
) -> None:
    """Invariant E1: Exact discrete martingale centering of both Null and zero-mean NIG grids."""
    exit_dte = int(math.floor(exit_frac * entry_dte))
    dt_hold = (entry_dte - exit_dte) / 365.0
    u = (np.arange(m, dtype=np.float64) + 0.5) / float(m)
    clip = 4.0

    fc_zero = SignalForecast(
        rv20_annualized_decimal=0.35,
        rv20_sample_count=20,
        weekly_atm_iv_decimal=iv_w,
        stretch_rv20=3.0,
        peer_signal_x=0.0,
        nig_mean=0.0,
        nig_scale=nig_scale,
        nig_df=nig_df,
        kappa_n=4.0,
        n_train_events=4,
        p_null=0.30,
        null_scale=0.075,
        null_df=8.0,
    )
    r_nig_zero = build_nig_log_return_grid(
        fc_zero, u, risk_free_rate_decimal=rate, dt_hold=dt_hold, log_return_clip=clip
    )
    r_nig_mean = build_nig_log_return_grid(
        replace(fc_zero, nig_mean=nig_mean),
        u,
        risk_free_rate_decimal=rate,
        dt_hold=dt_hold,
        log_return_clip=clip,
    )
    fwd = math.exp(rate * dt_hold)
    assert math.isclose(float(np.mean(np.exp(r_nig_zero))), fwd, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(
        float(np.mean(np.exp(r_nig_mean))),
        math.exp(nig_mean + rate * dt_hold),
        rel_tol=1e-11,
        abs_tol=1e-11,
    )

    exp_date = _BASE_DATE + timedelta(days=entry_dte)
    quotes = [
        OptionQuote(
            "M", _BASE_DATE, exp_date, "entry", "call", 100.0, 1.0, 1.1, iv_w, 100.0, entry_dte
        ),
        OptionQuote(
            "M", _BASE_DATE, exp_date, "entry", "put", 100.0, 1.0, 1.1, iv_w, 100.0, entry_dte
        ),
    ]
    smile = fit_entry_smile(quotes, 100.0, iv30)
    r_null = build_market_null_log_return_grid(
        smile,
        u,
        entry_dte_calendar=entry_dte,
        exit_dte_calendar=exit_dte,
        risk_free_rate_decimal=rate,
        log_return_clip=clip,
        term_structure_crush_ratio=crush,
    )
    assert math.isclose(float(np.mean(np.exp(r_null))), fwd, rel_tol=1e-11, abs_tol=1e-11)
    assert np.all(np.isfinite(r_null))


@given(
    spot=st.floats(min_value=25.0, max_value=450.0, allow_nan=False, allow_infinity=False),
    entry_dte=st.sampled_from((1, 2, 3, 5, 10)),
    zero_exit=st.booleans(),
    iv_w=st.floats(min_value=0.15, max_value=2.0, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.10, max_value=2.0, allow_nan=False, allow_infinity=False),
    rel_hs=st.floats(min_value=0.005, max_value=0.05, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=0.0, max_value=0.08, allow_nan=False, allow_infinity=False),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    x_val=st.floats(min_value=-25.0, max_value=25.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_kelly_no_trade_under_p_null_one_fair_bs_hypothesis(
    spot: float,
    entry_dte: int,
    zero_exit: bool,
    iv_w: float,
    iv30: float,
    rel_hs: float,
    rate: float,
    crush: float,
    gamma: float,
    x_val: float,
) -> None:
    """Invariant E2: No-Trade-Under-Efficiency + p_null=1.0 signal isolation on fair BS chains."""
    exit_dte = 0 if (zero_exit or entry_dte == 1) else entry_dte - 1
    ctx = _make_fair_bs_ctx(
        spot=spot,
        iv_w=iv_w,
        iv30=iv30,
        entry_dte=entry_dte,
        exit_dte=exit_dte,
        rate=rate,
        rel_half_spread=rel_hs,
        strike_mults=(0.82, 0.90, 0.95, 1.00, 1.05, 1.10, 1.18),
        training_observations=_SHARED_TRAIN,
    )
    opt = KellyStructureOptimizer(
        KellyConfig(
            p_null=1.0,
            risk_aversion_gamma=gamma,
            n_grid_points=51,
            term_structure_crush_ratio=crush,
        )
    )
    dec = opt.decide(ctx, override_signal_x=x_val)
    assert dec.structure_name == "NO_TRADE"
    assert dec.ce_log_wealth_bps == 0.0


@given(
    pnl_nig_list=st.lists(
        st.floats(min_value=-400.0, max_value=800.0, allow_nan=False, allow_infinity=False),
        min_size=21,
        max_size=21,
    ),
    pnl_null_list=st.lists(
        st.floats(min_value=-400.0, max_value=800.0, allow_nan=False, allow_infinity=False),
        min_size=21,
        max_size=21,
    ),
    p_null=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    gamma1=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    dgamma=st.floats(min_value=0.05, max_value=4.0, allow_nan=False, allow_infinity=False),
    kf=st.floats(min_value=0.10, max_value=1.0, allow_nan=False, allow_infinity=False),
    q_max=st.integers(min_value=2, max_value=40),
)
@_DEFAULT_SETTINGS
def test_kelly_concave_unimodality_binary_search_and_gamma_monotonicity_hypothesis(
    pnl_nig_list: list[float],
    pnl_null_list: list[float],
    p_null: float,
    gamma1: float,
    dgamma: float,
    kf: float,
    q_max: int,
) -> None:
    """Invariant E3: Discrete concavity of CRRA log-wealth, binary search & CRRA dominance."""
    pnl_nig = np.asarray(pnl_nig_list, dtype=np.float64)
    pnl_null = np.asarray(pnl_null_list, dtype=np.float64)
    sleeve = kf * 20_000.0
    w_nig = 1.0 - p_null
    w_null = p_null
    gamma2 = gamma1 + dgamma

    def _eval_obj(q: int, gamma: float) -> float:
        if q <= 0:
            return 0.0
        fq = float(q)
        wn = 1.0 + (fq * pnl_nig) / sleeve if w_nig > 0.0 else None
        wl = 1.0 + (fq * pnl_null) / sleeve if w_null > 0.0 else None
        if wn is not None and float(np.min(wn)) <= 1e-9:
            return -math.inf
        if wl is not None and float(np.min(wl)) <= 1e-9:
            return -math.inf
        return kf * mixture_ce_log_wealth(
            wn, wl, w_nig=w_nig, w_null=w_null, risk_aversion_gamma=gamma
        )

    vals1 = [_eval_obj(q, gamma1) for q in range(q_max + 1)]
    vals2 = [_eval_obj(q, gamma2) for q in range(q_max + 1)]

    # Pointwise CRRA dominance & concavity in q
    for q in range(q_max + 1):
        if math.isfinite(vals1[q]) and math.isfinite(vals2[q]):
            assert vals1[q] >= vals2[q] - 1e-11
    for q in range(1, q_max):
        if math.isfinite(vals1[q - 1]) and math.isfinite(vals1[q]) and math.isfinite(vals1[q + 1]):
            assert vals1[q + 1] - 2.0 * vals1[q] + vals1[q - 1] <= 1e-11

    # Exact discrete binary search vs brute-force argmax
    def _bin_search(gamma: float) -> int:
        lo, hi = 0, q_max
        while lo < hi:
            mid = (lo + hi) // 2
            if _eval_obj(mid + 1, gamma) > _eval_obj(mid, gamma):
                lo = mid + 1
            else:
                hi = mid
        return lo

    q1_star = _bin_search(gamma1)
    q2_star = _bin_search(gamma2)
    brute1 = max(range(q_max + 1), key=lambda q: (vals1[q], -q))
    brute2 = max(range(q_max + 1), key=lambda q: (vals2[q], -q))
    assert q1_star == brute1
    assert q2_star == brute2
    # Strictly single-crossing CRRA: higher gamma => weakly smaller q*
    # (tie-break equal argmax values conservatively; assert CE and unique argmax monotonicity)
    if vals2[q1_star] < max(vals2):
        assert q2_star <= q1_star
    assert _eval_obj(q2_star, gamma2) <= _eval_obj(q1_star, gamma1) + 1e-11


_SHARED_TRAIN: tuple[HistoricalEventRecord, ...] = _make_training_records(8)


@given(
    spot=st.floats(min_value=40.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    x_val=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    p1=st.floats(min_value=0.0, max_value=0.9, allow_nan=False, allow_infinity=False),
    dp=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=1.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_kelly_p_null_monotonic_shrinkage_and_boundary_isolation_hypothesis(
    spot: float,
    x_val: float,
    p1: float,
    dp: float,
    gamma: float,
) -> None:
    """Invariant E4: Fixed-structure risk/q/CE & portfolio CE shrink monotonically in p_null."""
    p2 = min(1.0, p1 + dp)
    ctx = _make_fair_bs_ctx(
        spot=spot,
        iv_w=0.80,
        iv30=0.45,
        entry_dte=2,
        exit_dte=1,
        rate=0.04,
        rel_half_spread=0.02,
        strike_mults=(0.82, 0.90, 0.95, 1.00, 1.05, 1.10, 1.18),
        training_observations=_SHARED_TRAIN,
    )
    opt1 = KellyStructureOptimizer(
        KellyConfig(p_null=p1, risk_aversion_gamma=gamma, n_grid_points=25)
    )
    opt2 = KellyStructureOptimizer(
        KellyConfig(p_null=p2, risk_aversion_gamma=gamma, n_grid_points=25)
    )
    _, evals1 = opt1.evaluate_all_structures(ctx, override_signal_x=x_val)
    _, evals2 = opt2.evaluate_all_structures(ctx, override_signal_x=x_val)

    for e1, e2 in zip(evals1, evals2, strict=True):
        assert e2.optimal_units <= e1.optimal_units
        assert e2.analytical_max_loss_dollars <= e1.analytical_max_loss_dollars + 1e-8
        assert e2.ce_log_wealth_bps <= e1.ce_log_wealth_bps + 1e-9

    best1 = max(e.ce_log_wealth_bps for e in evals1 if e.rejected_reason is None)
    best2 = max(e.ce_log_wealth_bps for e in evals2 if e.rejected_reason is None)
    assert best2 <= best1 + 1e-9

    # p_null == 0.0 boundary isolation on mixture_ce_log_wealth (zero dependence on null component)
    w_nig = np.asarray([0.95, 1.02, 1.10], dtype=np.float64)
    w_null_a = np.asarray([0.50, 0.90, 1.00], dtype=np.float64)
    w_null_b = np.asarray([1.20, 1.50, 2.00], dtype=np.float64)
    assert mixture_ce_log_wealth(
        w_nig, w_null_a, w_nig=1.0, w_null=0.0, risk_aversion_gamma=gamma
    ) == mixture_ce_log_wealth(w_nig, w_null_b, w_nig=1.0, w_null=0.0, risk_aversion_gamma=gamma)


@given(
    spot=st.floats(min_value=25.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    x_val=st.floats(min_value=-25.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    p_null=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=1.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    kf=st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_edge=st.floats(min_value=0.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    cap=st.floats(min_value=500.0, max_value=15_000.0, allow_nan=False, allow_infinity=False),
)
@_DEFAULT_SETTINGS
def test_kelly_defined_risk_decision_contract_hypothesis(
    spot: float,
    x_val: float,
    p_null: float,
    gamma: float,
    kf: float,
    min_edge: float,
    cap: float,
) -> None:
    """Invariant E5: Every TradeDecision satisfies defined-risk, net_calls >= 0 & min_edge."""
    ctx = _make_fair_bs_ctx(
        spot=spot,
        iv_w=0.75,
        iv30=0.45,
        entry_dte=3,
        exit_dte=1,
        rate=0.04,
        rel_half_spread=0.02,
        max_risk_cap_dollars=cap,
        training_observations=_SHARED_TRAIN,
    )
    opt = KellyStructureOptimizer(
        KellyConfig(
            p_null=p_null,
            risk_aversion_gamma=gamma,
            kelly_fraction=kf,
            min_edge_bps=min_edge,
            n_grid_points=31,
        )
    )
    dec = opt.decide(ctx, override_signal_x=x_val)
    assert math.isfinite(dec.ce_log_wealth_bps)
    assert math.isfinite(dec.expected_pnl_dollars)
    assert dec.net_call_contracts >= 0
    assert 0.0 <= dec.analytical_max_loss_dollars <= cap + 1e-9

    if dec.structure_name == "NO_TRADE":
        assert dec.quantity_units == 0
        assert dec.legs == ()
        assert dec.ce_log_wealth_bps == 0.0
    else:
        assert dec.quantity_units > 0
        assert len(dec.legs) >= 1
        assert dec.ce_log_wealth_bps >= min_edge - 1e-12
        audit = audit_structure_risk(
            dec.legs,
            max_risk_cap_dollars=cap,
            commission_per_contract_dollars=ctx.commission_per_contract_dollars,
            strict=True,
        )
        assert audit.accepted
        assert math.isclose(
            dec.analytical_max_loss_dollars,
            audit.analytical_max_loss_dollars,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_kelly_counterexamples_and_discrete_switch_theorem() -> None:
    """Deterministic regressions for Counterexamples #2-#6 plus discrete-switch caveat."""
    # Counterexample #2: Contango (iv30=0.80 > iv_w=0.40) previously leaked +516 bps trade
    ctx_contango = _make_fair_bs_ctx(
        spot=100.0,
        iv_w=0.40,
        iv30=0.80,
        entry_dte=2,
        exit_dte=1,
        rate=0.04,
        rel_half_spread=0.02,
    )
    smile_cont = fit_entry_smile(ctx_contango.entry_chain, 100.0, 0.80)
    assert smile_cont.implied_diffusive_iv_decimal <= smile_cont.iv0_entry_decimal + 1e-12
    assert (
        KellyStructureOptimizer(KellyConfig(p_null=1.0)).decide(ctx_contango).structure_name
        == "NO_TRADE"
    )

    # Counterexample #3: Partial crush (< 1.0) previously double-counted exit var (+69 bps)
    ctx_crush = _make_fair_bs_ctx(
        spot=100.0,
        iv_w=1.20,
        iv30=0.45,
        entry_dte=2,
        exit_dte=1,
        rate=0.04,
        rel_half_spread=0.02,
    )
    assert (
        KellyStructureOptimizer(KellyConfig(p_null=1.0, term_structure_crush_ratio=0.5))
        .decide(ctx_crush)
        .structure_name
        == "NO_TRADE"
    )

    # Counterexample #4: Huge finite x=1e200 previously overflowed x*x -> inf in predict_nig_mixture
    post = fit_nig_posterior(())
    pred = predict_nig_mixture(post, (), override_signal_x=1e200)
    assert math.isfinite(pred.nig_scale) and pred.nig_scale > 0.0

    # Counterexample #5: Re-clipping NIG grid after centering broke martingale at nig_scale=1.5
    u = (np.arange(201, dtype=np.float64) + 0.5) / 201.0
    fc = SignalForecast(
        rv20_annualized_decimal=0.35,
        rv20_sample_count=20,
        weekly_atm_iv_decimal=0.80,
        stretch_rv20=3.0,
        peer_signal_x=0.0,
        nig_mean=0.0,
        nig_scale=1.5,
        nig_df=4.0,
        kappa_n=4.0,
        n_train_events=0,
        p_null=0.0,
        null_scale=0.1,
        null_df=4.0,
        null_mean=0.0,
    )
    rn = build_nig_log_return_grid(
        fc, u, risk_free_rate_decimal=0.04, dt_hold=1.0 / 365.0, log_return_clip=4.0
    )
    assert math.isclose(
        float(np.mean(np.exp(rn))), math.exp(0.04 / 365.0), rel_tol=1e-12, abs_tol=1e-12
    )

    # Subtle Theorem: Discrete switch can raise portfolio max_loss while CE & per-leg risk fall
    ctx_sw = _make_fair_bs_ctx(
        spot=100.0,
        iv_w=0.90,
        iv30=0.45,
        entry_dte=2,
        exit_dte=1,
        rate=0.04,
        rel_half_spread=0.02,
        strike_mults=(0.80, 0.85, 0.90, 0.95, 0.975, 1.0, 1.025, 1.05, 1.10, 1.15, 1.20),
        training_observations=_make_training_records(12),
    )
    d_low = KellyStructureOptimizer(KellyConfig(p_null=0.10)).decide(ctx_sw, override_signal_x=0.5)
    d_mid = KellyStructureOptimizer(KellyConfig(p_null=0.20)).decide(ctx_sw, override_signal_x=0.5)
    assert d_low.structure_name == "bull_call_spread_wide"
    assert d_mid.structure_name == "bull_put_spread"
    assert d_mid.ce_log_wealth_bps < d_low.ce_log_wealth_bps
    assert d_mid.analytical_max_loss_dollars > d_low.analytical_max_loss_dollars
    # Holding any fixed structure across p_null=0.10 -> 0.20 reduces units & max loss:
    ev_low = {
        e.structure_name: e
        for e in KellyStructureOptimizer(KellyConfig(p_null=0.10)).evaluate_all_structures(
            ctx_sw, override_signal_x=0.5
        )[1]
    }
    ev_mid = {
        e.structure_name: e
        for e in KellyStructureOptimizer(KellyConfig(p_null=0.20)).evaluate_all_structures(
            ctx_sw, override_signal_x=0.5
        )[1]
    }
    for sname in ev_low:
        assert ev_mid[sname].optimal_units <= ev_low[sname].optimal_units
        assert (
            ev_mid[sname].analytical_max_loss_dollars
            <= ev_low[sname].analytical_max_loss_dollars + 1e-9
        )

    # Counterexample #6: Near-unity CRRA gamma = 1 + 2.22e-16 previously cancelled to -0.0
    w_ce6 = np.ones(21, dtype=np.float64)
    w_ce6[-1] = 1.0 + 1.0 / 20_000.0
    ce_g1 = mixture_ce_log_wealth(w_ce6, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0)
    ce_geps = mixture_ce_log_wealth(
        w_ce6, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0000000000000002
    )
    ce_g2 = mixture_ce_log_wealth(w_ce6, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=2.0)
    assert ce_g1 >= ce_geps >= ce_g2 > 2.3e-6

    # Empty-history n=0 prior exact recovery without 1-ULP round-trip drift
    post_id = fit_nig_posterior((), NIGPrior(beta0=0.4518093906468543, kappa0=4.6875))
    assert post_id.beta_n == 0.4518093906468543
    assert post_id.kappa_n == 4.6875
