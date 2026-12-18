"""Immortal minimal regressions and Hypothesis fuzz tests for every historical bug fixed.

Walks ``git log -p`` from commit 1 (``ce5b460``) through ``HEAD`` (``d708a66``) plus the
live ``sigma * sqrt(T)`` overflow fix in ``src/pricing/black_scholes.py``. Every item
``R01``--``R22`` pairs a fast deterministic minimal regression with a targeted
``@given`` Hypothesis fuzz test. Kept intentionally fast (not marked ``@pytest.mark.slow``).
"""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
import warnings
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import src.models as pkg_models
import src.strategy as pkg_strategy
from src.data.forensics_loader import (
    load_and_audit_market,
    to_daily_bars,
    to_earnings_reports,
    to_option_quotes,
)
from src.data.public_semis import map_reporting_wave
from src.models.ensemble import build_event_context, build_signal_forecast
from src.models.nig_peer import (
    NIGPrior,
    compute_raw_peer_composite,
    fit_nig_posterior,
    predict_nig_mixture,
)
from src.models.vol_stretch import compute_vol_stretch
from src.numeric import student_t_scale_correction
from src.pricing.black_scholes import (
    bs_greeks,
    bs_price,
    chain_atm_straddle_implied_move_decimal,
)
from src.pricing.smile_pricer import (
    IV_CLIP_MAX,
    IV_CLIP_MIN,
    MAX_ABS_CURV_REL_B,
    MAX_ABS_SKEW_REL_A,
    fit_entry_smile,
    market_implied_holding_variance,
)
from src.risk.payoff_engine import (
    MAX_ABS_CONTRACTS,
    audit_structure_risk,
    compute_realized_pnl,
    scale_legs_to_risk_cap,
)
from src.schemas import (
    AuditCode,
    CVMode,
    DailyBar,
    EarningsReport,
    EventContext,
    HistoricalEventRecord,
    OptionLeg,
    OptionQuote,
    OptionType,
    SignalForecast,
    TradeDecision,
)
from src.sim.market_generator import UNCONDITIONAL_JUMP_STD, GeneratorConfig, generate_market
from src.strategy.continuous_vol_ramp import (
    ContinuousVolRamp,
    index_entry_chain_by_strike,
    select_directional_strike,
)
from src.strategy.kelly_optimizer import (
    KellyConfig,
    KellyStructureOptimizer,
    build_market_null_log_return_grid,
    build_nig_log_return_grid,
    mixture_ce_log_wealth,
    summarize_trade_pnls,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

_FAST_SETTINGS = settings(max_examples=75, deadline=None, derandomize=True)
_DF_SETTINGS = settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)

_MARKET_4Q = generate_market(
    GeneratorConfig(world="world_a_full", n_quarters=4, seed=42), corrupt=False
)
_BARS_4Q = to_daily_bars(_MARKET_4Q.daily_bars)
_EARNS_4Q = to_earnings_reports(_MARKET_4Q.earnings)
_CHAINS_4Q = to_option_quotes(_MARKET_4Q.option_chains)
_TARGETS_4Q = tuple(
    sorted((r for r in _EARNS_4Q if r.role == "target"), key=lambda r: (r.report_date, r.event_id))
)
_BAR_CLOSE_BY_KEY: dict[tuple[str, date], float] = {
    (b.ticker, b.trade_date): b.close_per_share for b in _BARS_4Q
}

_BASE_ENTRY = date(2025, 7, 15)


def _make_bars(
    *,
    ticker: str = "REG",
    end_date: date = _BASE_ENTRY,
    spot: float = 100.0,
    daily_vol: float = 0.015,
    iv30: float = 0.45,
    n_bars: int = 25,
) -> tuple[DailyBar, ...]:
    raw = [spot * math.exp(daily_vol * (0.5 if i % 2 == 0 else -0.5)) for i in range(n_bars)]
    scale = spot / raw[-1]
    closes = [c * scale for c in raw]
    return tuple(
        DailyBar(
            ticker=ticker,
            trade_date=end_date - timedelta(days=n_bars - 1 - idx),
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
    spot: float = 100.0,
    iv_w: float = 0.80,
    iv30: float = 0.45,
    entry_dte: int = 2,
    exit_dte: int = 1,
    rate: float = 0.04,
    rel_half_spread: float = 0.02,
    ticker: str = "FAIR",
    strike_mults: Sequence[float] = (0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15),
    training_observations: tuple[HistoricalEventRecord, ...] = (),
) -> EventContext:
    entry_d = _BASE_ENTRY
    hold_days = max(1, entry_dte - exit_dte)
    exit_d = entry_d + timedelta(days=hold_days)
    exp_d = entry_d + timedelta(days=entry_dte)
    t_w = entry_dte / 365.0
    quotes: list[OptionQuote] = []
    opts: tuple[OptionType, OptionType] = ("call", "put")
    for mult in strike_mults:
        k = round(spot * mult, 4)
        for opt in opts:
            mid = float(bs_price(spot, k, t_w, rate, iv_w, opt))
            hs = max(0.01, mid * rel_half_spread)
            bid = max(0.0, round(mid - hs, 4))
            ask = max(0.01, bid + 1e-4, round(mid + hs, 4))
            quotes.append(
                OptionQuote(
                    ticker=ticker,
                    quote_date=entry_d,
                    expiration_date=exp_d,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=round(iv_w, 6),
                    underlying_spot_per_share=spot,
                    dte_calendar=entry_dte,
                )
            )
    return EventContext(
        event_id=f"{ticker}_EV",
        ticker=ticker,
        fiscal_quarter="2025Q3",
        report_date=entry_d if hold_days == 1 else exit_d,
        report_session="AMC" if hold_days == 1 else "BMO",
        entry_date=entry_d,
        exit_date=exit_d,
        expiration_date=exp_d,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=_make_bars(ticker=ticker, end_date=entry_d, spot=spot, iv30=iv30),
        entry_chain=tuple(quotes),
        peer_reports=(),
        training_observations=training_observations,
        risk_free_rate_decimal=rate,
    )


def _dummy_forecast(
    *,
    nig_mean: float = 0.0,
    nig_scale: float = 0.08,
    nig_df: float = 4.0,
    null_scale: float = 0.07,
    null_df: float = 10.0,
) -> SignalForecast:
    return SignalForecast(
        rv20_annualized_decimal=0.35,
        rv20_sample_count=20,
        weekly_atm_iv_decimal=0.80,
        stretch_rv20=3.0,
        peer_signal_x=0.0,
        nig_mean=nig_mean,
        nig_scale=nig_scale,
        nig_df=nig_df,
        kappa_n=4.0,
        n_train_events=0,
        p_null=0.30,
        null_scale=null_scale,
        null_df=null_df,
        null_mean=0.0,
    )


# ---------------------------------------------------------------------------
# R01 & R02 (0451f81, 55b9613): Forensics Step 5 crossed quotes & Step 6 spot bounds/NaN
# ---------------------------------------------------------------------------


def test_r01_forensics_crossed_quote_and_tolerance_minimal() -> None:
    """[R01 | 0451f81] Crossed quotes quarantine to 0/0; spot tolerance repairs or fails loud."""
    chains_x = _MARKET_4Q.option_chains.copy()
    chains_x.at[0, "bid"] = 10.0
    chains_x.at[0, "ask"] = 5.0
    res_x = load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains_x)
    assert len(res_x.option_chains) == len(chains_x) - 1
    assert len(res_x.quarantined_quotes) == 1
    assert float(res_x.quarantined_quotes.at[0, "bid"]) == 10.0
    assert float(res_x.quarantined_quotes.at[0, "ask"]) == 5.0
    assert any(i.code == AuditCode.CROSSED_QUOTE for i in res_x.audit_issues)

    chains_tol = _MARKET_4Q.option_chains.copy()
    c_key = (str(chains_tol.at[0, "ticker"]), chains_tol.at[0, "quote_date"])
    close_val = _BAR_CLOSE_BY_KEY[c_key]
    chains_tol.at[0, "underlying_spot"] = close_val + 0.01
    res_tol = load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains_tol)
    assert math.isclose(float(res_tol.option_chains.loc[0, "underlying_spot"]), close_val)
    assert any(i.code == AuditCode.PRESPLIT_ROUNDING_TIE for i in res_tol.audit_issues)

    chains_big = _MARKET_4Q.option_chains.copy()
    chains_big.at[0, "underlying_spot"] = close_val + 20.0
    with pytest.raises(ValueError, match="exceeds tolerance"):
        load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains_big)


def test_r02_nan_and_inf_spot_bypass_minimal() -> None:
    """[R02 | 55b9613] Non-finite underlying_spot (NaN, +Inf, -Inf) must never bypass Step 6."""
    for bad in (float("nan"), float("inf"), float("-inf")):
        chains_bad = _MARKET_4Q.option_chains.copy()
        chains_bad.at[0, "underlying_spot"] = bad
        with pytest.raises(ValueError, match="exceeds tolerance"):
            load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains_bad)


@given(
    row_idx=st.integers(min_value=0, max_value=len(_MARKET_4Q.option_chains) - 1),
    mode=st.sampled_from(("nan", "pos_inf", "neg_inf", "overshoot", "tiny_round", "crossed")),
    sign=st.sampled_from((-1.0, 1.0)),
    rel_bump=st.floats(min_value=5e-5, max_value=0.005, allow_nan=False, allow_infinity=False),
)
@_DF_SETTINGS
def test_r01_r02_forensics_spot_guard_and_crossed_quote_hypothesis(
    row_idx: int,
    mode: str,
    sign: float,
    rel_bump: float,
) -> None:
    """[R01, R02 | 0451f81, 55b9613] Fuzz Step 5 crossed quarantine & Step 6 finite/tolerance."""
    chains = _MARKET_4Q.option_chains.copy()
    key = (str(chains.at[row_idx, "ticker"]), chains.at[row_idx, "quote_date"])
    canonical_close = _BAR_CLOSE_BY_KEY[key]

    if mode in ("nan", "pos_inf", "neg_inf", "overshoot"):
        bad_val = {
            "nan": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "overshoot": canonical_close + sign * (0.25 * canonical_close + 2.0),
        }[mode]
        chains.at[row_idx, "underlying_spot"] = bad_val
        with pytest.raises(ValueError, match="exceeds tolerance"):
            load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains)
    elif mode == "tiny_round":
        delta = sign * max(1e-4, rel_bump * canonical_close)
        chains.at[row_idx, "underlying_spot"] = canonical_close + delta
        res = load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains)
        assert len(res.option_chains) == len(chains)
        assert math.isclose(
            float(res.option_chains.loc[row_idx, "underlying_spot"]), canonical_close
        )
        assert any(i.code == AuditCode.PRESPLIT_ROUNDING_TIE for i in res.audit_issues)
    else:
        chains.at[row_idx, "bid"] = 12.0
        chains.at[row_idx, "ask"] = 4.0
        res = load_and_audit_market(_MARKET_4Q.daily_bars, _MARKET_4Q.earnings, chains)
        assert len(res.option_chains) == len(chains) - 1
        assert len(res.quarantined_quotes) == 1
        assert float(res.quarantined_quotes.at[0, "bid"]) == 12.0
        assert float(res.quarantined_quotes.at[0, "ask"]) == 4.0
        assert any(i.code == AuditCode.CROSSED_QUOTE for i in res.audit_issues)


# ---------------------------------------------------------------------------
# R03 (55b9613): Half-empty TradeDecision consistency
# ---------------------------------------------------------------------------


def test_r03_half_empty_trade_decision_minimal() -> None:
    """[R03 | 55b9613] Reject half-empty active TradeDecision and non-zero/non-empty NO_TRADE."""
    exp_d = _BASE_ENTRY + timedelta(days=3)
    call_leg = OptionLeg("call", 100.0, exp_d, 1, 1.80, 2.00, 0.45)

    bad_cases: list[tuple[str, int, tuple[OptionLeg, ...], float, float, float, int]] = [
        ("long_atm_straddle", 0, (call_leg,), 200.0, 1.30, 201.30, 1),
        ("long_atm_straddle", 1, (), 0.0, 0.0, 0.0, 0),
        ("NO_TRADE", 1, (call_leg,), 200.0, 1.30, 201.30, 1),
        ("NO_TRADE", 0, (call_leg,), 0.0, 0.0, 0.0, 1),
        ("NO_TRADE", 0, (), 10.0, 0.0, 0.0, 0),
        ("NO_TRADE", 0, (), 0.0, 1.30, 0.0, 0),
        ("NO_TRADE", 0, (), 0.0, 0.0, 50.0, 0),
    ]
    for sname, qty, legs, debit, fee, loss, net_c in bad_cases:
        with pytest.raises(ValueError):
            TradeDecision(
                event_id="EV1",
                ticker="REG",
                entry_date=_BASE_ENTRY,
                strategy_name="strat",
                structure_name=sname,
                quantity_units=qty,
                legs=legs,
                entry_debit_dollars=debit,
                round_trip_commission_dollars=fee,
                analytical_max_loss_dollars=loss,
                net_call_contracts=net_c,
                expected_pnl_dollars=0.0,
                ce_log_wealth_bps=0.0,
            )


@given(
    is_no_trade=st.booleans(),
    qty=st.integers(min_value=0, max_value=3),
    n_legs=st.integers(min_value=0, max_value=2),
    debit=st.sampled_from((0.0, 150.0)),
    fee=st.sampled_from((0.0, 1.30)),
    loss=st.sampled_from((0.0, 151.30)),
)
@_FAST_SETTINGS
def test_r03_trade_decision_consistency_hypothesis(
    is_no_trade: bool,
    qty: int,
    n_legs: int,
    debit: float,
    fee: float,
    loss: float,
) -> None:
    """[R03 | 55b9613] Fuzz TradeDecision active iff (qty > 0 and legs) & zero-cost NO_TRADE."""
    exp_d = _BASE_ENTRY + timedelta(days=3)
    all_legs = (
        OptionLeg("call", 100.0, exp_d, 1, 1.80, 2.00, 0.45),
        OptionLeg("put", 95.0, exp_d, 1, 1.20, 1.40, 0.45),
    )
    legs = all_legs[:n_legs]
    net_calls = sum(lg.contracts for lg in legs if lg.option_type == "call")
    sname = "NO_TRADE" if is_no_trade else "long_otm_strangle"

    valid = (
        (qty == 0 and n_legs == 0 and debit == 0.0 and fee == 0.0 and loss == 0.0)
        if is_no_trade
        else (qty > 0 and n_legs > 0)
    )
    if valid:
        dec = TradeDecision(
            "EV1", "REG", _BASE_ENTRY, "s", sname, qty, legs, debit, fee, loss, net_calls, 0.0, 0.0
        )
        assert dec.structure_name == sname
    else:
        with pytest.raises(ValueError):
            TradeDecision(
                "EV1",
                "REG",
                _BASE_ENTRY,
                "s",
                sname,
                qty,
                legs,
                debit,
                fee,
                loss,
                net_calls,
                0.0,
                0.0,
            )


# ---------------------------------------------------------------------------
# R04 (ef23e98, 0bc3dd1, HEAD): Subnormal sigma*sqrt(T), gamma overflow & +inf overflow
# ---------------------------------------------------------------------------


def test_r04_bs_subnormal_and_inf_vol_minimal() -> None:
    """[R04 | ef23e98, 0bc3dd1, HEAD] Subnormal vol*sqrt(T), gamma denom & +inf limit."""
    opts: tuple[OptionType, OptionType] = ("call", "put")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for spot, strike, t_yr, rate, sigma in (
            (100.0, 100.0, 1e-200, 0.0, 1e-250),
            (100.0, 100.0, 1.0 / 365.0, 0.0, 1e-322),
            (1e-180, 1e-180, 1.0, 0.0, 1e-140),
            (1e300, 1e-300, 0.5, 0.05, 0.3),
        ):
            for opt in opts:
                p = bs_price(spot, strike, t_yr, rate, sigma, opt)
                g = bs_greeks(spot, strike, t_yr, rate, sigma, opt)
                assert np.all(np.isfinite(p))
                assert np.all(np.isfinite(g.gamma))
                assert np.all(np.isfinite(g.vega))

        # Live sigma * sqrt(T) overflowing float64 -> upper no-arbitrage limits (C=S, P=K*e^-rT)
        c_inf = bs_greeks(100.0, 100.0, 1e300, 0.0, 1e300, "call")
        p_inf = bs_greeks(100.0, 100.0, 1e300, 0.0, 1e300, "put")
        assert float(c_inf.price) == 100.0 and float(p_inf.price) == 100.0
        assert float(c_inf.delta) == 1.0 and float(p_inf.delta) == 0.0
        assert float(c_inf.gamma) == 0.0 and float(c_inf.vega) == 0.0
        assert float(c_inf.theta_per_year) == 0.0 and float(p_inf.theta_per_year) == 0.0

        p_rate_inf = bs_greeks(100.0, 100.0, 10.0, 0.05, 1e308, "put")
        k_pv = 100.0 * math.exp(-0.5)
        assert math.isclose(float(p_rate_inf.price), k_pv, rel_tol=1e-12)
        assert math.isclose(float(p_rate_inf.theta_per_year), 0.05 * k_pv, rel_tol=1e-12)


@given(
    log10_s=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    log10_k=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    log10_t=st.floats(min_value=-308.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    log10_sig=st.floats(min_value=-322.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    regime=st.sampled_from(("subnormal", "inf_vol")),
)
@_FAST_SETTINGS
def test_r04_bs_extreme_vol_sqrt_t_hypothesis(
    log10_s: float,
    log10_k: float,
    log10_t: float,
    log10_sig: float,
    regime: str,
) -> None:
    """[R04 | ef23e98, 0bc3dd1, HEAD] Warning-free BS prices/Greeks over 600+ orders of mag."""
    spot = 10.0**log10_s
    strike = 10.0**log10_k
    t_yr = 10.0**log10_t
    sigma = 10.0**log10_sig

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = float(bs_price(spot, strike, t_yr, 0.0, sigma, "call"))
        p = float(bs_price(spot, strike, t_yr, 0.0, sigma, "put"))
        assert math.isfinite(c) and 0.0 <= c <= spot + 1e-12 * spot
        assert math.isfinite(p) and 0.0 <= p <= strike + 1e-12 * strike
        if log10_sig + 0.5 * log10_t > 309.0:
            assert c == spot and p == strike

        if regime == "subnormal":
            g_t, g_sig = 10.0 ** (-abs(log10_t) - 10.0), 10.0 ** (-180.0)
        else:
            g_t, g_sig = 10.0 ** (10.0 + abs(log10_t) * 0.5), 10.0 ** (250.0)
        gc = bs_greeks(spot, strike, g_t, 0.0, g_sig, "call")
        gp = bs_greeks(spot, strike, g_t, 0.0, g_sig, "put")
        assert np.all(np.isfinite(gc.price)) and np.all(np.isfinite(gc.gamma))
        assert np.all(np.isfinite(gp.price)) and np.all(np.isfinite(gp.gamma))
        assert np.all(np.isfinite(gc.theta_per_year)) and np.all(np.isfinite(gp.theta_per_year))


# ---------------------------------------------------------------------------
# R05 (ef23e98, 0bc3dd1): 0-DTE extreme-rate overflow & live discount-factor overflow
# ---------------------------------------------------------------------------


def test_r05_zero_dte_and_discount_overflow_minimal() -> None:
    """[R05 | ef23e98, 0bc3dd1] T<=0 ignores extreme negative rate; live T>0 rejects overflow."""
    opts: tuple[OptionType, OptionType] = ("call", "put")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for t_zero in (0.0, -5.0):
            assert float(bs_price(105.0, 100.0, t_zero, -1000.0, 0.3, "call")) == 5.0
            assert float(bs_price(95.0, 100.0, t_zero, -1000.0, 0.3, "put")) == 5.0
            g = bs_greeks(100.0, 100.0, t_zero, -1000.0, 0.3, "call")
            assert float(g.gamma) == 0.0 and float(g.vega) == 0.0 and float(g.theta_per_year) == 0.0

        for opt in opts:
            with pytest.raises(ValueError, match="discount-factor overflow"):
                bs_price(100.0, 100.0, 100.0, -10.0, 0.2, opt)
            with pytest.raises(ValueError, match="discount-factor overflow"):
                bs_greeks(100.0, 100.0, 100.0, -10.0, 0.2, opt)


@given(
    spot=st.floats(min_value=1e-4, max_value=1e4, allow_nan=False, allow_infinity=False),
    strike=st.floats(min_value=1e-4, max_value=1e4, allow_nan=False, allow_infinity=False),
    t_nonpos=st.floats(min_value=-100.0, max_value=0.0, allow_nan=False, allow_infinity=False),
    neg_rate=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    sigma=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    t_pos=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    neg_rt=st.floats(min_value=701.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r05_zero_dte_rate_and_live_discount_overflow_hypothesis(
    spot: float,
    strike: float,
    t_nonpos: float,
    neg_rate: float,
    sigma: float,
    t_pos: float,
    neg_rt: float,
) -> None:
    """[R05 | ef23e98, 0bc3dd1] Fuzz T<=0 rate immunity & live T>0 discount overflow ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        gc = bs_greeks(spot, strike, t_nonpos, neg_rate, sigma, "call")
        assert math.isclose(float(gc.price), max(spot - strike, 0.0), rel_tol=1e-15, abs_tol=1e-15)
        assert float(gc.gamma) == 0.0 and float(gc.vega) == 0.0 and float(gc.theta_per_year) == 0.0

        bad_rate = -neg_rt / t_pos
        with pytest.raises(ValueError, match="discount-factor overflow"):
            bs_price(spot, strike, t_pos, bad_rate, 0.25, "call")
        with pytest.raises(ValueError, match="discount-factor overflow"):
            bs_greeks(spot, strike, t_pos, bad_rate, 0.25, "put")


# ---------------------------------------------------------------------------
# R06 (ef23e98): Chain metadata heterogeneity & duplicates
# ---------------------------------------------------------------------------


def test_r06_chain_metadata_validation_minimal() -> None:
    """[R06 | ef23e98] Entry/exit helpers reject wrong snapshot, mixed ticker/dates, or dupes."""
    ctx = _make_fair_bs_ctx()
    q0 = ctx.entry_chain[0]
    exit_leg = OptionLeg("call", q0.strike_per_share, q0.expiration_date, 1, 1.0, 1.1, 0.5)
    entry_q = list(ctx.entry_chain)

    bad_entry_cases = [
        [replace(q0, snapshot="exit"), *entry_q[1:]],
        [replace(q0, ticker="OTHER"), *entry_q[1:]],
        [replace(q0, quote_date=q0.quote_date - timedelta(days=1), dte_calendar=3), *entry_q[1:]],
        [
            replace(q0, expiration_date=q0.expiration_date + timedelta(days=1), dte_calendar=3),
            *entry_q[1:],
        ],
        [q0, q0, *entry_q[1:]],
    ]
    for bad in bad_entry_cases[:-1]:
        with pytest.raises(ValueError):
            fit_entry_smile(bad, 100.0, 0.45)
        with pytest.raises(ValueError):
            chain_atm_straddle_implied_move_decimal(bad, 100.0)
    with pytest.raises(ValueError, match="Duplicate"):
        chain_atm_straddle_implied_move_decimal(bad_entry_cases[-1], 100.0)

    exit_valid = [
        replace(q, snapshot="exit", quote_date=ctx.exit_date, dte_calendar=1) for q in entry_q
    ]
    ex0 = exit_valid[0]
    for bad_exit in (
        [entry_q[0], *exit_valid[1:]],
        [replace(ex0, ticker="OTHER"), *exit_valid[1:]],
        [replace(ex0, quote_date=ctx.entry_date, dte_calendar=2), *exit_valid[1:]],
    ):
        with pytest.raises(ValueError):
            compute_realized_pnl([exit_leg], bad_exit)


@given(
    fault=st.sampled_from(("snapshot", "ticker", "quote_date", "expiration_date", "duplicate")),
    target_idx=st.integers(min_value=0, max_value=13),
)
@_FAST_SETTINGS
def test_r06_chain_metadata_heterogeneity_hypothesis(fault: str, target_idx: int) -> None:
    """[R06 | ef23e98] Fuzz metadata faults at arbitrary indices in entry & exit chains."""
    ctx = _make_fair_bs_ctx()
    chain = list(ctx.entry_chain)
    idx = target_idx % len(chain)
    q = chain[idx]

    if fault == "snapshot":
        chain[idx] = replace(q, snapshot="exit")
    elif fault == "ticker":
        chain[idx] = replace(q, ticker="ZZZ")
    elif fault == "quote_date":
        chain[idx] = replace(q, quote_date=q.quote_date - timedelta(days=1), dte_calendar=3)
    elif fault == "expiration_date":
        chain[idx] = replace(
            q, expiration_date=q.expiration_date + timedelta(days=1), dte_calendar=3
        )
    else:
        chain.append(q)

    if fault != "duplicate":
        with pytest.raises(ValueError):
            fit_entry_smile(chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal)
    with pytest.raises(ValueError):
        chain_atm_straddle_implied_move_decimal(chain, ctx.entry_spot_per_share)


# ---------------------------------------------------------------------------
# R07 (ef23e98, 56958d7): Smile degenerate intercept & one-sided OTM bounds
# ---------------------------------------------------------------------------


def test_r07_smile_degradation_and_scenario403_minimal() -> None:
    """[R07 | ef23e98, 56958d7] Scenario 403 one-sided OTM calls & negative intercept degrade."""
    d_ent = date(2025, 5, 12)
    d_exp = date(2025, 5, 17)
    spot_403 = 18.6923
    otm_calls = (
        OptionQuote(
            "SMILE", d_ent, d_exp, "entry", "call", 34.0753, 0.05, 0.09, 0.8312, spot_403, 5
        ),
        OptionQuote(
            "SMILE", d_ent, d_exp, "entry", "call", 51.4673, 0.01, 0.03, 1.3325, spot_403, 5
        ),
    )
    sm_403 = fit_entry_smile(otm_calls, spot_403, 0.50)
    assert IV_CLIP_MIN <= sm_403.iv0_entry_decimal <= IV_CLIP_MAX
    assert abs(sm_403.skew_rel_a) <= MAX_ABS_SKEW_REL_A
    assert abs(sm_403.curv_rel_b) <= MAX_ABS_CURV_REL_B

    neg_c0_chain = (
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 100.0, 2.0, 2.2, 0.40, 100.0, 5),
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 120.0, 2.5, 2.7, 3.00, 100.0, 5),
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 80.0, 2.5, 2.7, 3.00, 100.0, 5),
    )
    # 3 strikes with sharp convexity still fits finite positive intercept, while extreme skew/curv
    # with two OTM points only degrades safely.
    bad_3 = (
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 130.0, 0.5, 0.6, 0.30, 100.0, 5),
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 145.0, 0.3, 0.4, 1.50, 100.0, 5),
        OptionQuote("NEG", d_ent, d_exp, "entry", "call", 160.0, 0.2, 0.3, 4.50, 100.0, 5),
    )
    sm_bad = fit_entry_smile(bad_3, 100.0, 0.50)
    assert IV_CLIP_MIN <= sm_bad.iv0_entry_decimal <= IV_CLIP_MAX
    assert abs(sm_bad.skew_rel_a) <= MAX_ABS_SKEW_REL_A
    assert abs(sm_bad.curv_rel_b) <= MAX_ABS_CURV_REL_B
    assert fit_entry_smile(neg_c0_chain, 100.0, 0.50).iv0_entry_decimal >= IV_CLIP_MIN


@given(
    spot=st.floats(min_value=10.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    side=st.sampled_from(("high_calls", "low_puts")),
    ivs=st.lists(
        st.floats(min_value=0.05, max_value=4.5, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=6,
    ),
    iv30=st.floats(min_value=0.10, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r07_one_sided_otm_smile_bounded_hypothesis(
    spot: float,
    side: str,
    ivs: list[float],
    iv30: float,
) -> None:
    """[R07 | ef23e98, 56958d7] Fuzz arbitrary one-sided OTM chains; coefficients stay bounded."""
    d_ent = _BASE_ENTRY
    d_exp = d_ent + timedelta(days=5)
    quotes: list[OptionQuote] = []
    opt: OptionType = "call" if side == "high_calls" else "put"
    for i, iv in enumerate(ivs):
        k = spot * (1.2 + 0.15 * i) if side == "high_calls" else spot * (0.85 - 0.08 * i)
        k = max(0.5, round(k, 4))
        quotes.append(OptionQuote("OTM", d_ent, d_exp, "entry", opt, k, 0.05, 0.15, iv, spot, 5))

    sm = fit_entry_smile(quotes, spot, iv30)
    assert IV_CLIP_MIN <= sm.iv0_entry_decimal <= IV_CLIP_MAX
    assert abs(sm.skew_rel_a) <= MAX_ABS_SKEW_REL_A + 1e-12
    assert abs(sm.curv_rel_b) <= MAX_ABS_CURV_REL_B + 1e-12
    assert sm.fit_degree in (0, 1, 2)


# ---------------------------------------------------------------------------
# R08 (ef23e98): Negative bid ordering & scale_legs_to_risk_cap float64 overflow
# ---------------------------------------------------------------------------


def test_r08_payoff_negative_bid_and_scale_overflow_minimal() -> None:
    """[R08 | ef23e98] Check bid < 0 before crossed; avoid float64 overflow in scaling."""
    exp_d = _BASE_ENTRY + timedelta(days=3)
    neg_bid = OptionLeg("call", 100.0, exp_d, 1, 0.0, 0.20, 0.45)
    object.__setattr__(neg_bid, "entry_bid_per_share", -0.5)
    with pytest.raises(ValueError, match="entry_bid_per_share >= 0"):
        audit_structure_risk([neg_bid], strict=True)

    spread_near_zero = [
        OptionLeg("put", 41.52, exp_d, +1, 2.90, 2.93, 0.45),
        OptionLeg("put", 44.03, exp_d, -1, 5.44, 5.48, 0.45),
    ]
    q_a = scale_legs_to_risk_cap(
        spread_near_zero, max_risk_cap_dollars=1e-7, commission_per_contract_dollars=0.0
    )
    assert q_a >= 1
    assert audit_structure_risk(
        [replace(lg, contracts=lg.contracts * q_a) for lg in spread_near_zero],
        max_risk_cap_dollars=1e-7,
        commission_per_contract_dollars=0.0,
        strict=True,
    ).accepted

    tiny_leg = [OptionLeg("call", 100.0, exp_d, +1, 0.0, 1e-12, 0.45)]
    q_b = scale_legs_to_risk_cap(
        tiny_leg, max_risk_cap_dollars=1e305, commission_per_contract_dollars=0.0
    )
    assert q_b == MAX_ABS_CONTRACTS


@given(
    ask=st.floats(min_value=1e-12, max_value=50.0, allow_nan=False, allow_infinity=False),
    log10_cap=st.floats(min_value=-8.0, max_value=305.0, allow_nan=False, allow_infinity=False),
    fee=st.sampled_from((0.0, 0.65)),
)
@_FAST_SETTINGS
def test_r08_scale_legs_extreme_caps_hypothesis(ask: float, log10_cap: float, fee: float) -> None:
    """[R08 | ef23e98] Fuzz tiny asks & extreme risk caps up to 1e305 without overflow."""
    exp_d = _BASE_ENTRY + timedelta(days=3)
    unit_legs = [OptionLeg("call", 100.0, exp_d, +1, 0.0, ask, 0.45)]
    cap = 10.0**log10_cap
    q = scale_legs_to_risk_cap(
        unit_legs, max_risk_cap_dollars=cap, commission_per_contract_dollars=fee
    )
    assert 0 <= q <= MAX_ABS_CONTRACTS
    if q > 0:
        assert audit_structure_risk(
            [replace(unit_legs[0], contracts=q)],
            max_risk_cap_dollars=cap,
            commission_per_contract_dollars=fee,
            strict=True,
        ).accepted
    if q < MAX_ABS_CONTRACTS:
        assert not audit_structure_risk(
            [replace(unit_legs[0], contracts=q + 1)],
            max_risk_cap_dollars=cap,
            commission_per_contract_dollars=fee,
            strict=False,
        ).accepted


# ---------------------------------------------------------------------------
# R09 (3d4af89): PIT bar truncation, future corruption, & live-production exit fallback
# ---------------------------------------------------------------------------


def test_r09_pit_truncation_and_live_fallback_minimal() -> None:
    """[R09 | 3d4af89] Truncating future bars/chains & post-entry corruption leave PIT intact."""
    target = _TARGETS_4Q[-1]
    base_ctx = build_event_context(_BARS_4Q, _EARNS_4Q, _CHAINS_4Q, target_event_id=target.event_id)

    trunc_bars = tuple(b for b in _BARS_4Q if b.trade_date <= base_ctx.entry_date)
    trunc_chains = tuple(q for q in _CHAINS_4Q if q.quote_date <= base_ctx.entry_date)
    ctx_live = build_event_context(
        trunc_bars, _EARNS_4Q, trunc_chains, target_event_id=target.event_id, cv_mode="pit"
    )
    assert ctx_live.entry_date == base_ctx.entry_date
    assert ctx_live.entry_spot_per_share == base_ctx.entry_spot_per_share
    assert ctx_live.price_history == base_ctx.price_history
    assert ctx_live.entry_date < ctx_live.exit_date <= ctx_live.expiration_date

    # Also verify BMO live-production fallback when bars stop strictly before report_date
    bmo_bars = _make_bars(ticker="BMO", end_date=_BASE_ENTRY, spot=100.0)
    bmo_rep_date = _BASE_ENTRY + timedelta(days=1)
    bmo_exp = _BASE_ENTRY + timedelta(days=3)
    bmo_ev = EarningsReport("BMO_Q1", "BMO", "target", "2025Q3", bmo_rep_date, "BMO", 1.0, 1.1)
    bmo_q = OptionQuote(
        "BMO", _BASE_ENTRY, bmo_exp, "entry", "call", 100.0, 3.0, 3.2, 0.5, 100.0, 3
    )
    bmo_ctx = build_event_context(
        bmo_bars, (bmo_ev,), (bmo_q,), target_event_id="BMO_Q1", cv_mode="pit"
    )
    assert bmo_ctx.entry_date == _BASE_ENTRY
    assert bmo_ctx.exit_date == bmo_rep_date


@given(
    q_idx=st.integers(min_value=0, max_value=len(_TARGETS_4Q) - 1),
    mutation=st.sampled_from(
        ("truncate_bars", "truncate_both", "duplicate_future", "poison_future_closes")
    ),
)
@_DF_SETTINGS
def test_r09_pit_post_entry_invariance_hypothesis(q_idx: int, mutation: str) -> None:
    """[R09 | 3d4af89] Fuzz post-entry truncations, duplicates & close poisoning in PIT mode."""
    target = _TARGETS_4Q[q_idx]
    base = build_event_context(
        _BARS_4Q, _EARNS_4Q, _CHAINS_4Q, target_event_id=target.event_id, cv_mode="pit"
    )
    ed = base.entry_date
    if mutation == "truncate_bars":
        bars_m = tuple(b for b in _BARS_4Q if b.trade_date <= ed or b.ticker != target.ticker)
        chains_m = _CHAINS_4Q
    elif mutation == "truncate_both":
        bars_m = tuple(b for b in _BARS_4Q if b.trade_date <= ed or b.ticker != target.ticker)
        chains_m = tuple(q for q in _CHAINS_4Q if q.quote_date <= ed or q.ticker != target.ticker)
    elif mutation == "duplicate_future":
        future_bars = tuple(b for b in _BARS_4Q if b.ticker == target.ticker and b.trade_date > ed)
        bars_m = _BARS_4Q + future_bars
        chains_m = _CHAINS_4Q
    else:
        bars_m = tuple(
            replace(
                b, close_per_share=b.close_per_share * 9.0, high_per_share=b.high_per_share * 9.0
            )
            if b.ticker == target.ticker and b.trade_date > ed
            else b
            for b in _BARS_4Q
        )
        chains_m = _CHAINS_4Q

    got = build_event_context(
        bars_m, _EARNS_4Q, chains_m, target_event_id=target.event_id, cv_mode="pit"
    )
    assert got.entry_date == base.entry_date
    assert got.entry_spot_per_share == base.entry_spot_per_share
    assert got.price_history == base.price_history
    assert got.entry_chain == base.entry_chain
    assert got.peer_reports == base.peer_reports
    assert got.training_observations == base.training_observations
    assert got.entry_date < got.exit_date <= got.expiration_date


# ---------------------------------------------------------------------------
# R10 (3d4af89): p_null == 1.0 / 0.0 zero-weight component isolation
# ---------------------------------------------------------------------------


def test_r10_p_null_boundary_isolation_minimal() -> None:
    """[R10 | 3d4af89] At p_null=1.0 all evaluations & decision are invariant to peer signal x."""
    ctx = _make_fair_bs_ctx(iv_w=1.10, iv30=0.45, entry_dte=2, exit_dte=1)
    opt = KellyStructureOptimizer(KellyConfig(p_null=1.0, n_grid_points=51))
    d1, e1 = opt.evaluate_all_structures(ctx, override_signal_x=-25.0)
    d2, e2 = opt.evaluate_all_structures(ctx, override_signal_x=+25.0)
    dec1 = opt.decide(ctx, override_signal_x=-25.0)
    dec2 = opt.decide(ctx, override_signal_x=+25.0)
    assert (
        dec1.structure_name, dec1.quantity_units, dec1.legs, dec1.entry_debit_dollars,
        dec1.round_trip_commission_dollars, dec1.analytical_max_loss_dollars,
        dec1.net_call_contracts, dec1.expected_pnl_dollars, dec1.ce_log_wealth_bps,
    ) == (
        dec2.structure_name, dec2.quantity_units, dec2.legs, dec2.entry_debit_dollars,
        dec2.round_trip_commission_dollars, dec2.analytical_max_loss_dollars,
        dec2.net_call_contracts, dec2.expected_pnl_dollars, dec2.ce_log_wealth_bps,
    )
    assert e1 == e2
    assert d1.null_scale == d2.null_scale


@given(
    x1=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    x2=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    gamma=st.sampled_from((1.0, 2.0)),
)
@_DF_SETTINGS
def test_r10_p_null_one_peer_invariance_hypothesis(x1: float, x2: float, gamma: float) -> None:
    """[R10 | 3d4af89] Fuzz arbitrary peer signals at p_null=1.0; zero information leakage."""
    ctx = _make_fair_bs_ctx(iv_w=1.10, iv30=0.45, entry_dte=2, exit_dte=1)
    opt = KellyStructureOptimizer(
        KellyConfig(p_null=1.0, risk_aversion_gamma=gamma, n_grid_points=51)
    )
    _, ev1 = opt.evaluate_all_structures(ctx, override_signal_x=x1)
    _, ev2 = opt.evaluate_all_structures(ctx, override_signal_x=x2)
    assert ev1 == ev2


# ---------------------------------------------------------------------------
# R11 (3d4af89): Current zero ATM straddle, strike selector exp overflow, & CE overflow
# ---------------------------------------------------------------------------


def test_r11_current_zero_atm_and_overflow_guards_minimal() -> None:
    """[R11 | 3d4af89] Guard current zero ATM straddle, exp(offset*move), and expm1(best_g)."""
    ctx = _make_fair_bs_ctx()
    zero_chain = tuple(
        replace(q, bid_per_share=0.0, ask_per_share=0.0) if q.strike_per_share == 100.0 else q
        for q in ctx.entry_chain
    )
    ctx_z = replace(ctx, entry_chain=zero_chain)
    fcast, vest = build_signal_forecast(ctx_z)
    assert vest.valid is False and vest.skip_reason == "implied_move <= 0"
    assert fcast.stretch_rv20 >= 1e-6
    assert ContinuousVolRamp().decide(ctx_z).structure_name == "NO_TRADE"

    calls, puts = index_entry_chain_by_strike(zero_chain)
    assert select_directional_strike(calls, 100.0, 1000.0, +0.5, strictly_above=100.0) == 115.0
    assert select_directional_strike(puts, 100.0, 1000.0, -0.5, strictly_below=100.0) == 85.0

    arb_chain = tuple(
        replace(q, bid_per_share=0.05, ask_per_share=0.10)
        if q.option_type == "call" and q.strike_per_share == 100.0
        else replace(q, bid_per_share=500.0, ask_per_share=501.0)
        if q.option_type == "call" and q.strike_per_share > 100.0
        else q
        for q in ctx.entry_chain
    )
    ctx_arb = replace(ctx, entry_chain=arb_chain, bankroll_dollars=10.0)
    dec_arb = KellyStructureOptimizer(
        KellyConfig(kelly_fraction=1.0, max_units_cap=200, n_grid_points=51)
    ).decide(ctx_arb)
    assert math.isfinite(dec_arb.ce_log_wealth_bps) and math.isfinite(dec_arb.expected_pnl_dollars)


@given(
    implied_move=st.floats(min_value=1.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    mult=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    bankroll=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
@_DF_SETTINGS
def test_r11_strike_selector_and_arb_ce_overflow_hypothesis(
    implied_move: float,
    mult: float,
    bankroll: float,
) -> None:
    """[R11 | 3d4af89] Fuzz huge implied moves & credit-arb tiny bankrolls; zero OverflowError."""
    ctx = _make_fair_bs_ctx()
    calls, puts = index_entry_chain_by_strike(ctx.entry_chain)
    k_up = select_directional_strike(calls, 100.0, implied_move, abs(mult), strictly_above=100.0)
    k_dn = select_directional_strike(puts, 100.0, implied_move, -abs(mult), strictly_below=100.0)
    assert k_up is not None and k_up > 100.0
    assert k_dn is not None and k_dn < 100.0

    arb_chain = tuple(
        replace(q, bid_per_share=0.05, ask_per_share=0.10)
        if q.option_type == "call" and q.strike_per_share == 100.0
        else replace(q, bid_per_share=500.0, ask_per_share=501.0)
        if q.option_type == "call" and q.strike_per_share > 100.0
        else q
        for q in ctx.entry_chain
    )
    dec = KellyStructureOptimizer(KellyConfig(kelly_fraction=1.0, n_grid_points=51)).decide(
        replace(ctx, entry_chain=arb_chain, bankroll_dollars=bankroll)
    )
    assert math.isfinite(dec.ce_log_wealth_bps) and math.isfinite(dec.expected_pnl_dollars)


# ---------------------------------------------------------------------------
# R12 (3d4af89): PEP 562 lazy package exports & ContinuousVolRamp isolation
# ---------------------------------------------------------------------------


def test_r12_lazy_exports_and_ramp_runtime_isolation_minimal() -> None:
    """[R12 | 3d4af89] All PEP 562 exports resolve; ContinuousVolRamp never loads nig_peer."""
    for mod in (pkg_models, pkg_strategy):
        importlib.reload(mod)
        for name in mod.__all__:
            assert getattr(mod, name) is not None
        nonexistent_attr = "NON_EXISTENT_EXPORT_XYZ"
        with pytest.raises(AttributeError):
            _ = getattr(mod, nonexistent_attr)

    res = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import src.strategy.continuous_vol_ramp; "
                "bad=[m for m in sys.modules if 'nig_peer' in m or 'ensemble' in m]; "
                "assert not bad, bad"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


@given(
    attr_name=st.text(
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_",
        min_size=1,
        max_size=24,
    ).filter(
        lambda s: (
            s not in set(pkg_models.__all__)
            and s not in set(pkg_strategy.__all__)
            and not s.startswith("__")
            and s
            not in {
                "TYPE_CHECKING",
                "annotations",
                "importlib",
                "nig_peer",
                "ensemble",
                "vol_stretch",
                "continuous_vol_ramp",
                "kelly_optimizer",
            }
        )
    )
)
@_FAST_SETTINGS
def test_r12_lazy_exports_unknown_attr_hypothesis(attr_name: str) -> None:
    """[R12 | 3d4af89] Fuzz arbitrary non-exported attribute names -> AttributeError."""
    for mod in (pkg_models, pkg_strategy):
        with pytest.raises(AttributeError):
            getattr(mod, attr_name)


# ---------------------------------------------------------------------------
# R13 (94656b3): Historical zero-ATM straddle across PIT / LOO / full_in_sample
# ---------------------------------------------------------------------------


def test_r13_historical_zero_atm_straddle_minimal() -> None:
    """[R13 | 94656b3] Zero historical ATM straddle maps to None without crashing Q+1."""
    q0 = _TARGETS_4Q[0]
    ctx0 = build_event_context(_BARS_4Q, _EARNS_4Q, _CHAINS_4Q, target_event_id=q0.event_id)
    atm0 = min(
        {q.strike_per_share for q in ctx0.entry_chain},
        key=lambda k: (abs(k - ctx0.entry_spot_per_share), k),
    )
    chains_z = tuple(
        replace(q, bid_per_share=0.0, ask_per_share=0.0)
        if (
            q.ticker == q0.ticker
            and q.snapshot == "entry"
            and q.quote_date == ctx0.entry_date
            and q.strike_per_share == atm0
        )
        else q
        for q in _CHAINS_4Q
    )
    modes: tuple[CVMode, ...] = ("pit", "loo", "full_in_sample")
    for mode in modes:
        ctx1 = build_event_context(
            _BARS_4Q, _EARNS_4Q, chains_z, target_event_id=_TARGETS_4Q[1].event_id, cv_mode=mode
        )
        by_id = {o.event_id: o for o in ctx1.training_observations}
        assert by_id[q0.event_id].entry_implied_move_decimal is None


@given(
    mask=st.integers(min_value=1, max_value=7),
    cv_mode=st.sampled_from(("pit", "loo", "full_in_sample")),
)
@_DF_SETTINGS
def test_r13_historical_zero_atm_subset_hypothesis(mask: int, cv_mode: str) -> None:
    """[R13 | 94656b3] Fuzz arbitrary subsets of zero-priced historical quarters across CV modes."""
    zeroed_keys: set[tuple[str, date, float]] = set()
    zeroed_ids: set[str] = set()
    for bit in range(3):
        if mask & (1 << bit):
            ev = _TARGETS_4Q[bit]
            ctx_i = build_event_context(
                _BARS_4Q, _EARNS_4Q, _CHAINS_4Q, target_event_id=ev.event_id
            )
            atm_k = min(
                {q.strike_per_share for q in ctx_i.entry_chain},
                key=lambda k: (abs(k - ctx_i.entry_spot_per_share), k),
            )
            zeroed_keys.add((ev.ticker, ctx_i.entry_date, atm_k))
            zeroed_ids.add(ev.event_id)

    chains_m = tuple(
        replace(q, bid_per_share=0.0, ask_per_share=0.0)
        if q.snapshot == "entry" and (q.ticker, q.quote_date, q.strike_per_share) in zeroed_keys
        else q
        for q in _CHAINS_4Q
    )
    mode_t = cast(CVMode, cv_mode)
    ctx_last = build_event_context(
        _BARS_4Q, _EARNS_4Q, chains_m, target_event_id=_TARGETS_4Q[3].event_id, cv_mode=mode_t
    )
    for obs in ctx_last.training_observations:
        if obs.event_id in zeroed_ids:
            assert obs.entry_implied_move_decimal is None
        elif obs.event_id in {t.event_id for t in _TARGETS_4Q[:3]}:
            assert (
                obs.entry_implied_move_decimal is not None and obs.entry_implied_move_decimal > 0.0
            )


# ---------------------------------------------------------------------------
# R14 (d2188be): AVGO reporting wave collision
# ---------------------------------------------------------------------------


def test_r14_avgo_wave_collision_minimal() -> None:
    """[R14 | d2188be] AVGO May/Jun & Aug/Sep/Dec calendar drift maps without wave collisions."""
    assert map_reporting_wave("AVGO", date(2022, 3, 3)) == "2022Q2"
    assert map_reporting_wave("AVGO", date(2022, 5, 26)) == "2022Q3"
    assert map_reporting_wave("AVGO", date(2023, 8, 31)) == "2023Q4"
    assert map_reporting_wave("AVGO", date(2019, 12, 12)) == "2020Q1"


@given(
    year=st.integers(min_value=2015, max_value=2035),
    off_q2=st.integers(min_value=0, max_value=20),
    off_q3=st.integers(min_value=0, max_value=20),
    off_q4=st.integers(min_value=0, max_value=20),
    off_q1=st.integers(min_value=0, max_value=20),
    ticker=st.sampled_from(("TSM", "NVDA", "AMD", "AVGO")),
    d_offset=st.integers(min_value=0, max_value=365),
)
@_FAST_SETTINGS
def test_r14_avgo_wave_monotonic_and_collision_free_hypothesis(
    year: int,
    off_q2: int,
    off_q3: int,
    off_q4: int,
    off_q1: int,
    ticker: str,
    d_offset: int,
) -> None:
    """[R14 | d2188be] Fuzz AVGO fiscal calendar windows -> 4 distinct chronological waves/yr."""
    avgo_dates = (
        date(year, 2, 20) + timedelta(days=off_q2),
        date(year, 5, 22) + timedelta(days=off_q3),
        date(year, 8, 22) + timedelta(days=off_q4),
        date(year, 11, 22) + timedelta(days=off_q1),
    )
    waves = [map_reporting_wave("AVGO", d) for d in avgo_dates]
    assert waves == [f"{year}Q2", f"{year}Q3", f"{year}Q4", f"{year + 1}Q1"]

    d1 = date(year, 1, 1) + timedelta(days=d_offset)
    d2 = d1 + timedelta(days=d_offset)
    w1, w2 = map_reporting_wave(ticker, d1), map_reporting_wave(ticker, d2)
    y1, q1 = int(w1[:4]), int(w1[5:])
    y2, q2 = int(w2[:4]), int(w2[5:])
    assert 1 <= q1 <= 4 and 1 <= q2 <= 4 and (y1, q1) <= (y2, q2)


# ---------------------------------------------------------------------------
# R15 (107b3b0): ex_best_trade_pnl negative-max clamping (previously untested!)
# ---------------------------------------------------------------------------


def test_r15_ex_best_trade_pnl_clamp_minimal() -> None:
    """[R15 | 107b3b0] Subtracting max(0, max(pnls)) ensures all-negative books aren't inflated."""
    s_neg = summarize_trade_pnls(
        [-100.0, -250.0, -50.0],
        ["long_atm_straddle"] * 3,
        [300.0, 300.0, 300.0],
    )
    assert s_neg["total_pnl"] == -400.0
    assert s_neg["ex_best_trade_pnl"] == -400.0  # Would wrongly be -350.0 without max(0.0, max)

    s_mix = summarize_trade_pnls([500.0, -100.0, 200.0], ["long_otm_call"] * 3, [400.0] * 3)
    assert s_mix["ex_best_trade_pnl"] == 100.0

    s_empty = summarize_trade_pnls([], [], [])
    assert s_empty["ex_best_trade_pnl"] == 0.0 and s_empty["total_pnl"] == 0.0


@given(
    pnls=st.lists(
        st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
        min_size=0,
        max_size=50,
    )
)
@_FAST_SETTINGS
def test_r15_ex_best_trade_pnl_clamp_hypothesis(pnls: list[float]) -> None:
    """[R15 | 107b3b0] Fuzz P/L sequences: ex_best_trade_pnl <= total_pnl and clamped at 0."""
    n = len(pnls)
    out = summarize_trade_pnls(pnls, ["long_otm_call"] * n, [1000.0] * n)
    expected = round(sum(pnls) - max(0.0, max(pnls)), 2) if pnls else 0.0
    assert out["ex_best_trade_pnl"] == expected
    assert out["ex_best_trade_pnl"] <= out["total_pnl"] + 0.011


# ---------------------------------------------------------------------------
# R16 (967bded): Forward-calibration volatility mismatch & martingale holding var
# ---------------------------------------------------------------------------


def test_r16_forward_calibration_vol_match_minimal() -> None:
    """[R16 | 967bded] Student-t variance matching & market-implied holding variance match."""
    df = 20.0
    target_std = float(UNCONDITIONAL_JUMP_STD)
    matched = target_std * student_t_scale_correction(df)
    assert math.isclose((matched**2) * df / (df - 2.0), target_std**2, rel_tol=1e-12)

    sm = fit_entry_smile(
        _make_fair_bs_ctx(iv_w=0.90, iv30=0.45, entry_dte=4, exit_dte=1).entry_chain, 100.0, 0.45
    )
    var_entry = (sm.iv0_entry_decimal**2) * (4.0 / 365.0)
    assert math.isclose(
        market_implied_holding_variance(sm, entry_dte_calendar=4, exit_dte_calendar=0),
        var_entry,
        rel_tol=1e-12,
    )
    hvar = market_implied_holding_variance(sm, entry_dte_calendar=4, exit_dte_calendar=1)
    assert 0.0 < hvar < var_entry


@given(
    df=st.floats(min_value=2.05, max_value=200.0, allow_nan=False, allow_infinity=False),
    target_std=st.floats(min_value=0.005, max_value=2.0, allow_nan=False, allow_infinity=False),
    iv_w=st.floats(min_value=0.20, max_value=1.80, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.15, max_value=1.80, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=15),
    exit_dte=st.integers(min_value=0, max_value=15),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r16_forward_vol_match_and_holding_var_hypothesis(
    df: float,
    target_std: float,
    iv_w: float,
    iv30: float,
    entry_dte: int,
    exit_dte: int,
    crush: float,
) -> None:
    """[R16 | 967bded] Fuzz Student-t scale correction & tower-property holding variance bounds."""
    adj = target_std * student_t_scale_correction(df)
    assert math.isclose((adj**2) * df / (df - 2.0), target_std**2, rel_tol=1e-12)

    ex_dte = min(exit_dte, entry_dte)
    ctx = _make_fair_bs_ctx(iv_w=iv_w, iv30=iv30, entry_dte=entry_dte, exit_dte=0)
    sm = fit_entry_smile(ctx.entry_chain, 100.0, iv30)
    var_entry = (sm.iv0_entry_decimal**2) * (entry_dte / 365.0)
    hvar = market_implied_holding_variance(
        sm, entry_dte_calendar=entry_dte, exit_dte_calendar=ex_dte, term_structure_crush_ratio=crush
    )
    assert 0.0 <= hvar <= var_entry + 1e-15


# ---------------------------------------------------------------------------
# R17 (56958d7, 0bc3dd1): Phantom Jensen drift & post-centering re-clipping
# ---------------------------------------------------------------------------


def test_r17_phantom_jensen_drift_minimal() -> None:
    """[R17 | 56958d7, 0bc3dd1] Null & NIG grids preserve exact martingale mean exp(r*dt)."""
    u = (np.arange(201, dtype=np.float64) + 0.5) / 201.0
    dt_hold = 1.0 / 365.0
    fc = _dummy_forecast(nig_mean=0.0, nig_scale=1.5, nig_df=4.0)
    rn = build_nig_log_return_grid(
        fc, u, risk_free_rate_decimal=0.04, dt_hold=dt_hold, log_return_clip=4.0
    )
    assert math.isclose(float(np.mean(np.exp(rn))), math.exp(0.04 * dt_hold), rel_tol=1e-12)

    sm = fit_entry_smile(_make_fair_bs_ctx(iv_w=0.90, iv30=0.45).entry_chain, 100.0, 0.45)
    r0 = build_market_null_log_return_grid(
        sm,
        u,
        entry_dte_calendar=2,
        exit_dte_calendar=1,
        risk_free_rate_decimal=0.04,
        log_return_clip=4.0,
        term_structure_crush_ratio=0.75,
    )
    assert math.isclose(float(np.mean(np.exp(r0))), math.exp(0.04 * dt_hold), rel_tol=1e-12)


@given(
    nig_scale=st.floats(min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False),
    nig_df=st.floats(min_value=2.05, max_value=50.0, allow_nan=False, allow_infinity=False),
    nig_mean=st.floats(min_value=-0.25, max_value=0.25, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=-0.02, max_value=0.10, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=15),
    exit_offset=st.integers(min_value=0, max_value=14),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r17_martingale_centering_hypothesis(
    nig_scale: float,
    nig_df: float,
    nig_mean: float,
    rate: float,
    entry_dte: int,
    exit_offset: int,
    crush: float,
) -> None:
    """[R17 | 56958d7, 0bc3dd1] Fuzz return grids: exact martingale exp(r*dt) zero drift."""
    exit_dte = min(exit_offset, entry_dte - 1)
    dt_hold = (entry_dte - exit_dte) / 365.0
    u = (np.arange(101, dtype=np.float64) + 0.5) / 101.0

    fc = _dummy_forecast(nig_mean=nig_mean, nig_scale=nig_scale, nig_df=nig_df)
    rn = build_nig_log_return_grid(
        fc, u, risk_free_rate_decimal=rate, dt_hold=dt_hold, log_return_clip=4.0
    )
    assert math.isclose(
        float(np.mean(np.exp(rn))), math.exp(nig_mean + rate * dt_hold), rel_tol=1e-11
    )

    sm = fit_entry_smile(
        _make_fair_bs_ctx(iv_w=0.90, iv30=0.45, entry_dte=entry_dte, exit_dte=exit_dte).entry_chain,
        100.0,
        0.45,
    )
    r0 = build_market_null_log_return_grid(
        sm,
        u,
        entry_dte_calendar=entry_dte,
        exit_dte_calendar=exit_dte,
        risk_free_rate_decimal=rate,
        log_return_clip=4.0,
        term_structure_crush_ratio=crush,
    )
    assert math.isclose(float(np.mean(np.exp(r0))), math.exp(rate * dt_hold), rel_tol=1e-11)


# ---------------------------------------------------------------------------
# R18 (56958d7, 0bc3dd1): Unanchored null strangles, contango iv30>iv_w, partial crush
# ---------------------------------------------------------------------------


def test_r18_unanchored_null_contango_and_partial_crush_minimal() -> None:
    """[R18 | 56958d7, 0bc3dd1] Fair BS, contango iv30>iv_w, & partial crush -> NO_TRADE."""
    for iv_w, iv30, crush in ((0.90, 0.45, 1.0), (0.40, 0.80, 1.0), (1.20, 0.45, 0.5)):
        ctx = _make_fair_bs_ctx(iv_w=iv_w, iv30=iv30, entry_dte=2, exit_dte=1)
        sm = fit_entry_smile(ctx.entry_chain, 100.0, iv30)
        assert sm.implied_diffusive_iv_decimal <= sm.iv0_entry_decimal + 1e-12
        dec = KellyStructureOptimizer(
            KellyConfig(p_null=1.0, term_structure_crush_ratio=crush)
        ).decide(ctx)
        assert dec.structure_name == "NO_TRADE"


@given(
    spot=st.floats(min_value=25.0, max_value=300.0, allow_nan=False, allow_infinity=False),
    iv_w=st.floats(min_value=0.20, max_value=1.50, allow_nan=False, allow_infinity=False),
    iv30=st.floats(min_value=0.15, max_value=1.80, allow_nan=False, allow_infinity=False),
    entry_dte=st.integers(min_value=1, max_value=10),
    exit_offset=st.integers(min_value=0, max_value=9),
    crush=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    hs=st.floats(min_value=0.005, max_value=0.05, allow_nan=False, allow_infinity=False),
    rate=st.floats(min_value=0.0, max_value=0.06, allow_nan=False, allow_infinity=False),
)
@_DF_SETTINGS
def test_r18_no_trade_under_p_null_one_with_contango_and_crush_hypothesis(
    spot: float,
    iv_w: float,
    iv30: float,
    entry_dte: int,
    exit_offset: int,
    crush: float,
    hs: float,
    rate: float,
) -> None:
    """[R18 | 56958d7, 0bc3dd1] Fuzz contango/backwardation + partial crush under p_null=1.0."""
    exit_dte = min(exit_offset, entry_dte - 1)
    ctx = _make_fair_bs_ctx(
        spot=spot,
        iv_w=iv_w,
        iv30=iv30,
        entry_dte=entry_dte,
        exit_dte=exit_dte,
        rate=rate,
        rel_half_spread=hs,
    )
    dec = KellyStructureOptimizer(
        KellyConfig(p_null=1.0, term_structure_crush_ratio=crush, n_grid_points=51)
    ).decide(ctx)
    assert dec.structure_name == "NO_TRADE"


# ---------------------------------------------------------------------------
# R19 (56958d7, d09d3f4): Single-sided / sparse unpaired chains
# ---------------------------------------------------------------------------


def test_r19_single_sided_sparse_chain_minimal() -> None:
    """[R19 | 56958d7, d09d3f4] Unpaired calls/puts skip cleanly; bad metadata still raises."""
    base = _make_fair_bs_ctx()
    ramp = ContinuousVolRamp()
    kelly = KellyStructureOptimizer(KellyConfig(n_grid_points=51))
    opt_side: OptionType
    for opt_side in ("call", "put"):
        single = replace(
            base, entry_chain=(next(q for q in base.entry_chain if q.option_type == opt_side),)
        )
        vest = compute_vol_stretch(single)
        assert vest.valid is False and vest.skip_reason == "no_paired_atm_straddle"
        assert ramp.decide(single).structure_name == "NO_TRADE"
        assert kelly.decide(single).net_call_contracts >= 0

    dup_chain = replace(base, entry_chain=(base.entry_chain[0], base.entry_chain[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        compute_vol_stretch(dup_chain)


@given(pattern=st.sampled_from(("calls_only", "puts_only", "disjoint_sides")))
@_DF_SETTINGS
def test_r19_single_sided_sparse_chain_hypothesis(pattern: str) -> None:
    """[R19 | 56958d7, d09d3f4] Fuzz sparse chains lacking a paired call+put at any strike."""
    base = _make_fair_bs_ctx()
    if pattern == "calls_only":
        sparse = tuple(q for q in base.entry_chain if q.option_type == "call")
    elif pattern == "puts_only":
        sparse = tuple(q for q in base.entry_chain if q.option_type == "put")
    else:
        sparse = tuple(
            q
            for q in base.entry_chain
            if (q.option_type == "call" and q.strike_per_share >= 105.0)
            or (q.option_type == "put" and q.strike_per_share <= 95.0)
        )
    ctx_s = replace(base, entry_chain=sparse)
    vest = compute_vol_stretch(ctx_s)
    assert vest.valid is False and vest.skip_reason == "no_paired_atm_straddle"
    assert ContinuousVolRamp().decide(ctx_s).structure_name == "NO_TRADE"
    dec = KellyStructureOptimizer(KellyConfig(n_grid_points=51)).decide(ctx_s)
    assert dec.net_call_contracts >= 0 and math.isfinite(dec.ce_log_wealth_bps)


# ---------------------------------------------------------------------------
# R20 (b4891c0, 0bc3dd1): VNM CRRA mixture linearity & near-unity gamma cancellation
# ---------------------------------------------------------------------------


def test_r20_vnm_crra_and_near_unity_gamma_minimal() -> None:
    """[R20 | b4891c0, 0bc3dd1] Exact VNM CRRA mixture & smooth gamma -> 1+ convergence."""
    w = np.ones(21, dtype=np.float64)
    w[-1] = 1.0 + 1.0 / 20_000.0
    ce1 = mixture_ce_log_wealth(w, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0)
    ce_eps = mixture_ce_log_wealth(
        w, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=1.0000000000000002
    )
    ce2 = mixture_ce_log_wealth(w, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=2.0)
    assert ce1 >= ce_eps >= ce2 > 2.3e-6

    w_a = np.asarray([0.6, 1.5], dtype=np.float64)
    w_b = np.asarray([1.0, 1.1], dtype=np.float64)
    ce_mix = mixture_ce_log_wealth(w_a, w_b, w_nig=0.7, w_null=0.3, risk_aversion_gamma=2.0)
    ce_a = mixture_ce_log_wealth(w_a, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=2.0)
    ce_b = mixture_ce_log_wealth(w_b, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=2.0)
    # VNM linearity holds in U(W)=W^(1-gamma): exp(-CE_mix) == 0.7*exp(-CE_a) + 0.3*exp(-CE_b)
    assert math.isclose(
        math.exp(-ce_mix), 0.7 * math.exp(-ce_a) + 0.3 * math.exp(-ce_b), rel_tol=1e-12
    )
    assert ce_mix < 0.7 * ce_a + 0.3 * ce_b  # Strict Jensen penalty vs broken linear mix of CEs


@given(
    w_nig=st.lists(
        st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=21,
    ),
    w_null=st.lists(
        st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=21,
    ),
    p_null=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    log10_eps=st.floats(min_value=-16.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r20_vnm_crra_and_gamma_cancellation_hypothesis(
    w_nig: list[float],
    w_null: list[float],
    p_null: float,
    log10_eps: float,
) -> None:
    """[R20 | b4891c0, 0bc3dd1] Fuzz VNM power-utility mixture & near-unity gamma stability."""
    a_nig = np.asarray(w_nig, dtype=np.float64)
    a_null = np.asarray(w_null, dtype=np.float64)
    gamma = 1.0 + (10.0**log10_eps)
    ce1 = mixture_ce_log_wealth(
        a_nig, a_null, w_nig=1.0 - p_null, w_null=p_null, risk_aversion_gamma=1.0
    )
    ce_g = mixture_ce_log_wealth(
        a_nig, a_null, w_nig=1.0 - p_null, w_null=p_null, risk_aversion_gamma=gamma
    )
    assert math.isfinite(ce_g) and ce_g <= ce1 + 1e-13
    if gamma >= 1.05:
        a = 1.0 - gamma
        ce_a = mixture_ce_log_wealth(a_nig, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=gamma)
        ce_b = mixture_ce_log_wealth(a_null, None, w_nig=1.0, w_null=0.0, risk_aversion_gamma=gamma)
        lhs = math.exp(a * ce_g)
        rhs = (1.0 - p_null) * math.exp(a * ce_a) + p_null * math.exp(a * ce_b)
        assert math.isclose(lhs, rhs, rel_tol=1e-10, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# R21 (0bc3dd1): Huge |x| hypot overflow guard & n=0 prior exact recovery
# ---------------------------------------------------------------------------


def test_r21_nig_huge_x_and_empty_prior_minimal() -> None:
    """[R21 | 0bc3dd1] predict_nig_mixture uses math.hypot at |x|=1e200; n=0 recovers prior."""
    post = fit_nig_posterior((), NIGPrior(beta0=0.4518093906468543, kappa0=4.6875))
    assert post.beta_n == 0.4518093906468543 and post.kappa_n == 4.6875
    pred = predict_nig_mixture(post, (), override_signal_x=1e200)
    assert math.isfinite(pred.nig_scale) and pred.nig_scale > 0.0


@given(
    log10_x=st.floats(min_value=100.0, max_value=250.0, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from((-1.0, 1.0)),
    beta0=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    kappa0=st.floats(min_value=0.2, max_value=50.0, allow_nan=False, allow_infinity=False),
    nu0=st.floats(min_value=2.5, max_value=50.0, allow_nan=False, allow_infinity=False),
    s0=st.floats(min_value=0.01, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@_FAST_SETTINGS
def test_r21_nig_huge_x_and_empty_prior_hypothesis(
    log10_x: float,
    sign: float,
    beta0: float,
    kappa0: float,
    nu0: float,
    s0: float,
) -> None:
    """[R21 | 0bc3dd1] Fuzz huge |x| in hypot & exact bit recovery of NIGPrior at n=0."""
    prior = NIGPrior(beta0=beta0, kappa0=kappa0, nu0=nu0, s0=s0)
    post = fit_nig_posterior((), prior)
    assert (post.beta_n, post.kappa_n, post.nu_n, post.s_n) == (beta0, kappa0, nu0, s0)

    x_big = sign * (10.0**log10_x)
    pred = predict_nig_mixture(post, (), override_signal_x=x_big)
    expected_scale = s0 * abs(x_big) / math.sqrt(kappa0)
    assert math.isfinite(pred.nig_scale) and math.isclose(
        pred.nig_scale, expected_scale, rel_tol=1e-12
    )


# ---------------------------------------------------------------------------
# R22 (d2188be): Optional paired revenue fields & non-dilution on EPS-only reports
# ---------------------------------------------------------------------------


def test_r22_optional_revenue_and_non_dilution_minimal() -> None:
    """[R22 | d2188be] Reject unpaired revenue fields; average only present surprises."""
    with pytest.raises(ValueError, match="both None or both set"):
        EarningsReport(
            "R1", "TSM", "peer_primary", "2024Q1", _BASE_ENTRY, "BMO", 1.0, 1.2, 100.0, None
        )
    with pytest.raises(ValueError, match="both None or both set"):
        EarningsReport(
            "R2", "TSM", "peer_primary", "2024Q1", _BASE_ENTRY, "BMO", 1.0, 1.2, None, 110.0
        )

    eps_only = EarningsReport("R3", "TSM", "peer_primary", "2024Q1", _BASE_ENTRY, "BMO", 1.0, 1.2)
    assert eps_only.revenue_surprise_decimal is None
    assert math.isclose(compute_raw_peer_composite((eps_only,)), 0.2, rel_tol=1e-12)


@given(
    eps_est=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    eps_act=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    rev_est=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    rev_act=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
    one_sided=st.sampled_from(("est_only", "act_only", "paired", "neither")),
)
@_FAST_SETTINGS
def test_r22_optional_revenue_non_dilution_hypothesis(
    eps_est: float,
    eps_act: float,
    rev_est: float,
    rev_act: float,
    one_sided: Literal["est_only", "act_only", "paired", "neither"],
) -> None:
    """[R22 | d2188be] Fuzz optional revenue pairing & zero-dilution peer composite averaging."""
    r_est = rev_est if one_sided in ("est_only", "paired") else None
    r_act = rev_act if one_sided in ("act_only", "paired") else None
    if one_sided in ("est_only", "act_only"):
        with pytest.raises(ValueError, match="both None or both set"):
            EarningsReport(
                "RF",
                "TSM",
                "peer_primary",
                "2024Q1",
                _BASE_ENTRY,
                "BMO",
                eps_est,
                eps_act,
                r_est,
                r_act,
            )
        return

    rep = EarningsReport(
        "RF", "TSM", "peer_primary", "2024Q1", _BASE_ENTRY, "BMO", eps_est, eps_act, r_est, r_act
    )
    comps = [rep.eps_surprise_decimal]
    if rep.revenue_surprise_decimal is not None:
        comps.append(rep.revenue_surprise_decimal)
    assert math.isclose(compute_raw_peer_composite((rep,)), sum(comps) / len(comps), rel_tol=1e-12)
