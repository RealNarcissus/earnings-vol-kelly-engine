"""Mandatory adversarial oracles for Slice 3: lookahead isolation, model-free invariance,
p_null monotonicity, extreme domain/arbitrage guards, ramp continuity, and 4-world CV checks.

100% offline, deterministic, and timezone-invariant.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data.forensics_loader import (
    to_daily_bars,
    to_earnings_reports,
    to_option_quotes,
)
from src.models.ensemble import build_event_context
from src.pricing import bs_price, fit_entry_smile
from src.risk import audit_structure_risk
from src.schemas import (
    DailyBar,
    EarningsReport,
    EventContext,
    HistoricalEventRecord,
    OptionQuote,
    SignalForecast,
    WorldName,
)
from src.sim.market_generator import GeneratorConfig, generate_market
from src.strategy import (
    CANONICAL_STRUCTURES,
    ContinuousVolRamp,
    ContinuousVolRampConfig,
    KellyConfig,
    KellyStructureOptimizer,
    compute_ramp_target_budget,
)

DIRECTIONAL_STRUCTURES: frozenset[str] = frozenset(
    {
        "long_atm_call",
        "long_otm_call",
        "bull_call_spread_atm",
        "bull_call_spread_wide",
        "bull_put_spread",
        "long_atm_put",
        "long_otm_put",
        "bear_put_spread_atm",
        "bear_put_spread_wide",
        "bear_call_spread",
    }
)


def _poison_market_after_entry(
    daily_bars: tuple[DailyBar, ...],
    earnings: tuple[EarningsReport, ...],
    option_chains: tuple[OptionQuote, ...],
    *,
    entry_date: date,
    target_ticker: str,
    target_expiration: date,
) -> tuple[tuple[DailyBar, ...], tuple[EarningsReport, ...], tuple[OptionQuote, ...]]:
    """Violently corrupt all post-entry data, target exit chains, and same-day AMC actuals."""
    poisoned_bars: list[DailyBar] = []
    for bar in daily_bars:
        if bar.trade_date > entry_date:
            poisoned_bars.append(
                DailyBar(
                    ticker=bar.ticker,
                    trade_date=bar.trade_date,
                    open_per_share=bar.open_per_share * 4.5,
                    high_per_share=bar.high_per_share * 5.0,
                    low_per_share=bar.low_per_share * 4.0,
                    close_per_share=bar.close_per_share * 4.75,
                    volume_shares=bar.volume_shares + 99_999_999,
                    iv30_decimal=3.75,
                )
            )
        else:
            poisoned_bars.append(bar)

    poisoned_earnings: list[EarningsReport] = []
    for rep in earnings:
        is_future = rep.report_date > entry_date
        is_same_day_amc = rep.report_date == entry_date and rep.session == "AMC"
        if is_future or is_same_day_amc:
            poisoned_earnings.append(
                EarningsReport(
                    event_id=rep.event_id,
                    ticker=rep.ticker,
                    role=rep.role,
                    fiscal_quarter=rep.fiscal_quarter,
                    report_date=rep.report_date,
                    session=rep.session,
                    eps_estimate_per_share=rep.eps_estimate_per_share,
                    eps_actual_per_share=rep.eps_estimate_per_share + 99.0,
                    revenue_estimate_millions=rep.revenue_estimate_millions,
                    revenue_actual_millions=(
                        rep.revenue_estimate_millions * 9.5
                        if rep.revenue_estimate_millions is not None
                        else None
                    ),
                    guidance_estimate_millions=rep.guidance_estimate_millions,
                    guidance_actual_millions=(
                        rep.guidance_estimate_millions * 8.5
                        if rep.guidance_estimate_millions is not None
                        else None
                    ),
                )
            )
        else:
            poisoned_earnings.append(rep)

    poisoned_chains: list[OptionQuote] = []
    for q in option_chains:
        is_target_exit = (
            q.ticker == target_ticker
            and q.snapshot == "exit"
            and q.expiration_date == target_expiration
            and q.quote_date > entry_date
        )
        is_future_quote = q.quote_date > entry_date
        if is_target_exit or is_future_quote:
            # Keep quote_date/expiration_date/dte_calendar valid, mutate spot/bid/ask/iv violently
            poisoned_chains.append(
                OptionQuote(
                    ticker=q.ticker,
                    quote_date=q.quote_date,
                    expiration_date=q.expiration_date,
                    snapshot=q.snapshot,
                    option_type=q.option_type,
                    strike_per_share=q.strike_per_share,
                    bid_per_share=q.bid_per_share + 123.45,
                    ask_per_share=q.ask_per_share + 234.56,
                    iv_decimal=4.95,
                    underlying_spot_per_share=q.underlying_spot_per_share * 6.0,
                    dte_calendar=q.dte_calendar,
                    volume_contracts=q.volume_contracts + 50_000,
                    open_interest_contracts=q.open_interest_contracts + 50_000,
                )
            )
        else:
            poisoned_chains.append(q)

    return tuple(poisoned_bars), tuple(poisoned_earnings), tuple(poisoned_chains)


# ---------------------------------------------------------------------------
# 1. Future-Poisoning Lookahead Oracle
# ---------------------------------------------------------------------------


def test_future_poisoning_lookahead_oracle_bit_for_bit_identical() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars = to_daily_bars(market.daily_bars)
    earnings = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)

    target_reports = [r for r in earnings if r.role == "target"]
    assert len(target_reports) == 16

    ramp = ContinuousVolRamp()
    kelly_naive = KellyStructureOptimizer(KellyConfig(p_null=0.0, n_grid_points=101))
    kelly_shrunk = KellyStructureOptimizer(KellyConfig(p_null=0.30, n_grid_points=101))

    saw_bmo = False
    saw_amc = False
    saw_zero_dte = False
    saw_same_day_amc_peer = False

    for rep in target_reports:
        ctx_clean = build_event_context(
            bars,
            earnings,
            chains,
            target_event_id=rep.event_id,
            cv_mode="pit",
            risk_free_rate_decimal=market.config.risk_free_rate,
        )
        if rep.session == "BMO":
            saw_bmo = True
        else:
            saw_amc = True
        if ctx_clean.exit_dte_calendar == 0:
            saw_zero_dte = True

        same_day_amc_peers = [
            p
            for p in earnings
            if p.fiscal_quarter == rep.fiscal_quarter
            and p.ticker != rep.ticker
            and p.report_date == ctx_clean.entry_date
            and p.session == "AMC"
        ]
        if same_day_amc_peers:
            saw_same_day_amc_peer = True
            # Verify same-day AMC peer was strictly excluded from ctx_clean.peer_reports
            clean_peer_ids = {p.event_id for p in ctx_clean.peer_reports}
            for sdp in same_day_amc_peers:
                assert sdp.event_id not in clean_peer_ids

        p_bars, p_earnings, p_chains = _poison_market_after_entry(
            bars,
            earnings,
            chains,
            entry_date=ctx_clean.entry_date,
            target_ticker=ctx_clean.ticker,
            target_expiration=ctx_clean.expiration_date,
        )
        ctx_poisoned = build_event_context(
            p_bars,
            p_earnings,
            p_chains,
            target_event_id=rep.event_id,
            cv_mode="pit",
            risk_free_rate_decimal=market.config.risk_free_rate,
        )

        # Bit-for-bit identical EventContext
        assert ctx_poisoned == ctx_clean

        # Bit-for-bit identical TradeDecisions across all three engines
        assert ramp.decide(ctx_poisoned) == ramp.decide(ctx_clean)
        assert kelly_naive.decide(ctx_poisoned) == kelly_naive.decide(ctx_clean)
        assert kelly_shrunk.decide(ctx_poisoned) == kelly_shrunk.decide(ctx_clean)

    assert saw_bmo
    assert saw_amc
    assert saw_zero_dte
    assert saw_same_day_amc_peer


# ---------------------------------------------------------------------------
# 2. Model-Free Peer / Training Invariance Oracle
# ---------------------------------------------------------------------------


def test_continuous_vol_ramp_model_free_peer_and_training_invariance() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=10, seed=11))
    bars = to_daily_bars(market.daily_bars)
    earnings = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)
    target_reports = [r for r in earnings if r.role == "target"]

    ctx_base = build_event_context(
        bars,
        earnings,
        chains,
        target_event_id=target_reports[-1].event_id,
        cv_mode="pit",
    )
    assert len(ctx_base.training_observations) >= 5

    # Mutate peer_reports and training_observations violently
    extreme_peer = EarningsReport(
        event_id="FAKE_PEER_EXTREME",
        ticker="FAKE_PEER",
        role="peer_primary",
        fiscal_quarter=ctx_base.fiscal_quarter,
        report_date=ctx_base.entry_date - timedelta(days=5),
        session="BMO",
        eps_estimate_per_share=1.0,
        eps_actual_per_share=50.0,
        revenue_estimate_millions=100.0,
        revenue_actual_millions=900.0,
        guidance_estimate_millions=100.0,
        guidance_actual_millions=900.0,
    )
    flipped_training = tuple(
        replace(
            obs,
            exit_spot_per_share=obs.entry_spot_per_share * (
                obs.entry_spot_per_share / obs.exit_spot_per_share
            ),
        )
        for obs in reversed(ctx_base.training_observations)
    )

    ctx_mutated_1 = replace(
        ctx_base,
        peer_reports=(extreme_peer,),
        training_observations=flipped_training,
    )
    ctx_mutated_2 = replace(ctx_base, peer_reports=(), training_observations=())

    ramp = ContinuousVolRamp()
    d0 = ramp.decide(ctx_base)
    d1 = ramp.decide(ctx_mutated_1)
    d2 = ramp.decide(ctx_mutated_2)

    assert d0.forecast is None
    assert d1 == d0
    assert d2 == d0


# ---------------------------------------------------------------------------
# 3. p_null Monotonicity Oracle
# ---------------------------------------------------------------------------


def test_p_null_monotonicity_oracle_fixed_and_full_14_structures() -> None:
    # Build a clean fair-vol event with strong positive NIG posterior and strong positive x
    entry_date = date(2025, 4, 15)
    exit_date = date(2025, 4, 16)
    exp_date = date(2025, 4, 18)
    spot = 100.0
    iv30 = 0.40
    # Match weekly ATM IV to fair unconditional Student-t null jump + diffusive vol
    fair_weekly_iv = 0.84

    closes = [100.0 * math.exp(0.015 * math.sin(i)) for i in range(25)]
    closes[-1] = spot
    bars = tuple(
        DailyBar(
            ticker="TGT",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )

    strikes = [75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0]
    dte = (exp_date - entry_date).days
    chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, dte / 365.0, 0.045, fair_weekly_iv, opt))
            hs = max(0.01, mid * 0.03)
            chain.append(
                OptionQuote(
                    ticker="TGT",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=max(0.0, mid - hs),
                    ask_per_share=mid + hs,
                    iv_decimal=fair_weekly_iv,
                    underlying_spot_per_share=spot,
                    dte_calendar=dte,
                )
            )

    # Strong positive slope beta_n > 0 in training history
    train_obs: list[HistoricalEventRecord] = []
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
        train_obs.append(
            HistoricalEventRecord(
                event_id=f"H_{i}",
                ticker="TGT",
                fiscal_quarter=f"Q{i}",
                entry_date=ed,
                exit_date=xd,
                entry_spot_per_share=100.0,
                exit_spot_per_share=100.0 * math.exp(r_i),
                peer_reports=(rep,),
            )
        )

    ctx = EventContext(
        event_id="TGT_2025Q1",
        ticker="TGT",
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
        peer_reports=(),
        training_observations=tuple(train_obs),
    )

    p_null_grid = [0.0, 0.15, 0.30, 0.50, 0.75, 1.0]
    fixed_units: list[int] = []
    fixed_ce_bps: list[float] = []
    best_directional_units: list[int] = []
    best_directional_ce: list[float] = []

    for p_null in p_null_grid:
        opt = KellyStructureOptimizer(
            KellyConfig(p_null=p_null, min_edge_bps=0.0, n_grid_points=201)
        )
        _, evals = opt.evaluate_all_structures(ctx, override_signal_x=2.2)

        call_ev = next(e for e in evals if e.structure_name == "long_atm_call")
        fixed_units.append(call_ev.optimal_units)
        fixed_ce_bps.append(call_ev.ce_log_wealth_bps)

        dir_evals = [e for e in evals if e.structure_name in DIRECTIONAL_STRUCTURES]
        best_dir = max(dir_evals, key=lambda e: e.ce_log_wealth_bps)
        best_directional_units.append(best_dir.optimal_units)
        best_directional_ce.append(best_dir.ce_log_wealth_bps)

    # Strong positive edge at p_null=0
    assert fixed_units[0] > 0
    assert fixed_ce_bps[0] > 0.0
    assert best_directional_units[0] > 0

    # Strictly non-increasing across p_null sweep
    for prev_u, next_u in zip(fixed_units, fixed_units[1:], strict=False):
        assert next_u <= prev_u
    for prev_ce, next_ce in zip(fixed_ce_bps, fixed_ce_bps[1:], strict=False):
        assert next_ce <= prev_ce + 1e-9
    for prev_dce, next_dce in zip(best_directional_ce, best_directional_ce[1:], strict=False):
        assert next_dce <= prev_dce + 1e-9

    # At p_null = 1.0 (pure zero-drift symmetric null), directional allocation shrinks to 0
    assert fixed_units[-1] == 0
    assert best_directional_units[-1] == 0


# ---------------------------------------------------------------------------
# 4. Extreme Domain & Arbitrage Guards
# ---------------------------------------------------------------------------


def test_extreme_domain_and_zero_max_loss_arbitrage_guards() -> None:
    entry_date = date(2025, 5, 1)
    exit_date = date(2025, 5, 2)
    # 0-DTE at exit (expiration_date == exit_date)
    exp_date = exit_date
    spot = 100.0
    iv30 = 0.45

    closes = [100.0 * math.exp(0.01 * ((-1) ** i)) for i in range(25)]
    closes[-1] = spot
    bars = tuple(
        DailyBar(
            ticker="ARB",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=500_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )

    # Normal 0-DTE chain for x = ±50 and n = 0, 1
    strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0]
    normal_chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, 1.0 / 365.0, 0.045, 0.80, opt))
            hs = max(0.01, mid * 0.03)
            normal_chain.append(
                OptionQuote(
                    ticker="ARB",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=max(0.0, mid - hs),
                    ask_per_share=mid + hs,
                    iv_decimal=0.80,
                    underlying_spot_per_share=spot,
                    dte_calendar=1,
                )
            )

    one_obs = HistoricalEventRecord(
        event_id="ARB_H0",
        ticker="ARB",
        fiscal_quarter="2024Q4",
        entry_date=date(2025, 1, 10),
        exit_date=date(2025, 1, 11),
        entry_spot_per_share=100.0,
        exit_spot_per_share=108.0,
        peer_reports=(),
    )

    cfg = KellyConfig(p_null=0.30, max_units_cap=50, n_grid_points=101)
    opt = KellyStructureOptimizer(cfg)

    t0 = time.perf_counter()
    for n_obs_tuple in ((), (one_obs,)):
        ctx = EventContext(
            event_id="ARB_2025Q1",
            ticker="ARB",
            fiscal_quarter="2025Q1",
            report_date=entry_date,
            report_session="AMC",
            entry_date=entry_date,
            exit_date=exit_date,
            expiration_date=exp_date,
            entry_spot_per_share=spot,
            entry_iv30_decimal=iv30,
            price_history=bars,
            entry_chain=tuple(normal_chain),
            peer_reports=(),
            training_observations=n_obs_tuple,
        )
        for ext_x in (-50.0, 50.0):
            decision = opt.decide(ctx, override_signal_x=ext_x)
            assert math.isfinite(decision.expected_pnl_dollars)
            assert math.isfinite(decision.ce_log_wealth_bps)
            assert 0 <= decision.quantity_units <= cfg.max_units_cap
            if decision.structure_name != "NO_TRADE":
                audit_structure_risk(
                    decision.legs,
                    max_risk_cap_dollars=ctx.max_risk_cap_dollars,
                    commission_per_contract_dollars=ctx.commission_per_contract_dollars,
                    strict=True,
                )

    # Synthetic zero-max-loss arbitrage chain:
    # Make call(105) bid = 12.0 > call(100) ask = 4.0 so bull_call_spread_atm collects $800 credit
    # with $0 max loss (arbitrage!), verifying zero-division guard and max_units_cap enforcement.
    arb_chain: list[OptionQuote] = []
    for q in normal_chain:
        if q.option_type == "call" and q.strike_per_share == 100.0:
            arb_chain.append(replace(q, bid_per_share=3.8, ask_per_share=4.0))
        elif q.option_type == "call" and q.strike_per_share > 100.0:
            arb_chain.append(replace(q, bid_per_share=12.0, ask_per_share=12.2))
        else:
            arb_chain.append(q)

    ctx_arb = EventContext(
        event_id="ARB_ZERO_LOSS",
        ticker="ARB",
        fiscal_quarter="2025Q1",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(arb_chain),
        peer_reports=(),
        training_observations=(one_obs,),
    )
    arb_decision = opt.decide(ctx_arb, override_signal_x=1.0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Extreme/arbitrage guard took {elapsed:.3f}s (>= 1.0s)"
    assert 0 <= arb_decision.quantity_units <= cfg.max_units_cap
    assert math.isfinite(arb_decision.expected_pnl_dollars)
    assert math.isfinite(arb_decision.ce_log_wealth_bps)
    if arb_decision.structure_name != "NO_TRADE":
        res = audit_structure_risk(
            arb_decision.legs,
            max_risk_cap_dollars=ctx_arb.max_risk_cap_dollars,
            commission_per_contract_dollars=ctx_arb.commission_per_contract_dollars,
            strict=True,
        )
        assert res.accepted
        assert res.net_call_contracts >= 0


# ---------------------------------------------------------------------------
# 5. ContinuousVolRamp Continuity Oracle
# ---------------------------------------------------------------------------


def test_continuous_vol_ramp_continuity_and_audited_structures() -> None:
    cfg = ContinuousVolRampConfig()
    assert cfg.pivot == 3.0
    assert cfg.deadzone == 0.5
    assert cfg.ramp_span == 1.8
    assert cfg.otm_move_mult == 0.5
    assert cfg.wing_width_mult == 1.0
    cap = 5_000.0

    # Dense sweep across [0.2, 5.5] verifying exact continuity (zero step jumps)
    grid = np.linspace(0.2, 5.5, 5301)  # step = 0.001
    budgets: list[float] = []
    regimes: list[str] = []
    for s in grid:
        regime, budget = compute_ramp_target_budget(float(s), cap, cfg)
        assert 0.0 <= budget <= cap
        regimes.append(regime)
        budgets.append(budget)

    # Max step delta for step=0.001 is (0.001 / ramp_span) * cap
    max_expected_step = (0.001 / cfg.ramp_span) * cap + 1e-6
    for b0, b1 in zip(budgets, budgets[1:], strict=False):
        assert abs(b1 - b0) <= max_expected_step

    # Exact boundary checks at pivot ± deadzone and ± (deadzone + ramp_span)
    lower = cfg.pivot - cfg.deadzone  # 2.5
    upper = cfg.pivot + cfg.deadzone  # 3.5
    assert compute_ramp_target_budget(lower, cap, cfg) == ("skip", 0.0)
    assert compute_ramp_target_budget(cfg.pivot, cap, cfg) == ("skip", 0.0)
    assert compute_ramp_target_budget(upper, cap, cfg) == ("skip", 0.0)
    assert compute_ramp_target_budget(lower - cfg.ramp_span - 0.1, cap, cfg) == ("long_vol", cap)
    assert compute_ramp_target_budget(upper + cfg.ramp_span + 0.1, cap, cfg) == ("short_vol", cap)
    assert regimes[0] == "long_vol"
    assert regimes[-1] == "short_vol"

    # End-to-end audited trade checks across long_vol, skip, short_vol regimes
    entry_date = date(2025, 6, 10)
    exit_date = date(2025, 6, 11)
    exp_date = date(2025, 6, 13)
    spot = 100.0
    ramp = ContinuousVolRamp(cfg)

    def _ctx_with_event_diffusive_ratio(ratio: float) -> EventContext:
        # Construct a consistent term structure with exact event/diffusive ratio:
        # sigma_event = ratio * (sigma_diff / sqrt(252)).
        diffusive_iv = 0.36
        t_w = 3.0 / 365.0
        t_30 = 30.0 / 365.0
        event_sigma = ratio * diffusive_iv / math.sqrt(252.0)
        iv30 = math.sqrt((event_sigma**2 + diffusive_iv**2 * t_30) / t_30)
        iv_w = math.sqrt((event_sigma**2 + diffusive_iv**2 * t_w) / t_w)
        daily_step = 0.02
        closes = [100.0 * math.exp(daily_step * (0.5 if i % 2 == 0 else -0.5)) for i in range(25)]
        closes[-1] = spot
        bars = tuple(
            DailyBar(
                ticker="VOL",
                trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
                open_per_share=c,
                high_per_share=c * 1.01,
                low_per_share=c * 0.99,
                close_per_share=c,
                volume_shares=1_000_000,
                iv30_decimal=iv30,
            )
            for idx, c in enumerate(closes)
        )
        strikes = [float(k) for k in np.arange(50.0, 151.0, 5.0)]
        chain = tuple(
            OptionQuote(
                ticker="VOL",
                quote_date=entry_date,
                expiration_date=exp_date,
                snapshot="entry",
                option_type=opt,
                strike_per_share=k,
                bid_per_share=max(
                    0.0, float(bs_price(spot, k, t_w, 0.045, iv_w, opt)) * 0.97
                ),
                ask_per_share=max(
                    0.02, float(bs_price(spot, k, t_w, 0.045, iv_w, opt)) * 1.03
                ),
                iv_decimal=iv_w,
                underlying_spot_per_share=spot,
                dte_calendar=3,
            )
            for k in strikes
            for opt in ("call", "put")
        )
        return EventContext(
            event_id="VOL_TEST",
            ticker="VOL",
            fiscal_quarter="2025Q2",
            report_date=entry_date,
            report_session="AMC",
            entry_date=entry_date,
            exit_date=exit_date,
            expiration_date=exp_date,
            entry_spot_per_share=spot,
            entry_iv30_decimal=iv30,
            price_history=bars,
            entry_chain=chain,
            peer_reports=(),
            training_observations=(),
        )

    # Low event/diffusive ratio -> cheap vol -> long_otm_strangle
    dec_long = ramp.decide(_ctx_with_event_diffusive_ratio(0.5))
    assert dec_long.structure_name == "long_otm_strangle"
    assert dec_long.forecast is None
    assert audit_structure_risk(dec_long.legs, strict=True).accepted

    # Neutral event/diffusive ratio -> deadzone -> NO_TRADE
    dec_skip = ramp.decide(_ctx_with_event_diffusive_ratio(3.0))
    assert dec_skip.structure_name == "NO_TRADE"
    assert dec_skip.forecast is None

    # High event/diffusive ratio -> rich vol -> short_iron_condor
    dec_short = ramp.decide(_ctx_with_event_diffusive_ratio(4.5))
    assert dec_short.structure_name == "short_iron_condor"
    assert dec_short.forecast is None
    assert audit_structure_risk(dec_short.legs, strict=True).accepted


# ---------------------------------------------------------------------------
# 6. CV Isolation & 4-World Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "world",
    [
        "world_a_full",
        "world_b_broken_peer",
        "world_c_fair_vol",
        "world_d_efficient_null",
    ],
)
def test_cv_isolation_and_all_14_structures_risk_invariants_across_4_worlds(
    world: WorldName,
) -> None:
    market = generate_market(GeneratorConfig(world=world, n_quarters=8, seed=7))
    bars = to_daily_bars(market.daily_bars)
    earnings = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)
    target_reports = [r for r in earnings if r.role == "target"]

    # Check PIT vs LOO isolation on middle event (index 4)
    mid_rep = target_reports[4]
    ctx_pit = build_event_context(
        bars, earnings, chains, target_event_id=mid_rep.event_id, cv_mode="pit"
    )
    ctx_loo = build_event_context(
        bars, earnings, chains, target_event_id=mid_rep.event_id, cv_mode="loo"
    )

    assert len(ctx_pit.training_observations) == 4
    for obs in ctx_pit.training_observations:
        assert obs.event_id != mid_rep.event_id
        assert obs.exit_date <= ctx_pit.entry_date

    assert len(ctx_loo.training_observations) == 7
    for obs in ctx_loo.training_observations:
        assert obs.event_id != mid_rep.event_id
        assert obs.entry_date != ctx_loo.entry_date

    # Injecting index i into LOO training_observations MUST raise ValueError
    injected_self = HistoricalEventRecord(
        event_id=mid_rep.event_id,
        ticker=ctx_loo.ticker,
        fiscal_quarter=ctx_loo.fiscal_quarter,
        entry_date=ctx_loo.entry_date,
        exit_date=ctx_loo.exit_date,
        entry_spot_per_share=ctx_loo.entry_spot_per_share,
        exit_spot_per_share=ctx_loo.entry_spot_per_share * 1.02,
        peer_reports=(),
    )
    with pytest.raises(ValueError, match="LOO training_observations must exclude"):
        replace(ctx_loo, training_observations=ctx_loo.training_observations + (injected_self,))

    # Evaluate all 14 canonical structures on ctx_pit and verify invariants
    opt = KellyStructureOptimizer(KellyConfig(p_null=0.30, n_grid_points=101))
    _, evals = opt.evaluate_all_structures(ctx_pit)
    assert tuple(e.structure_name for e in evals) == CANONICAL_STRUCTURES
    assert len(evals) == 14

    for ev in evals:
        assert math.isfinite(ev.ce_log_wealth_bps)
        assert math.isfinite(ev.expected_pnl_dollars)
        assert ev.analytical_max_loss_dollars <= ctx_pit.max_risk_cap_dollars + 1e-9
        if ev.unit_legs:
            net_calls = sum(leg.contracts for leg in ev.unit_legs if leg.option_type == "call")
            assert net_calls >= 0
        if ev.optimal_units > 0 and ev.rejected_reason is None:
            scaled = tuple(
                replace(leg, contracts=leg.contracts * ev.optimal_units) for leg in ev.unit_legs
            )
            audit = audit_structure_risk(
                scaled,
                max_risk_cap_dollars=ctx_pit.max_risk_cap_dollars,
                commission_per_contract_dollars=ctx_pit.commission_per_contract_dollars,
                strict=True,
            )
            assert audit.accepted
            assert audit.net_call_contracts >= 0
            assert audit.analytical_max_loss_dollars <= ctx_pit.max_risk_cap_dollars


# ---------------------------------------------------------------------------
# 7. Cold Gate #2 Regression Oracles
# ---------------------------------------------------------------------------


def test_pit_bar_truncation_and_live_production_all_16_quarters() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars = to_daily_bars(market.daily_bars)
    earnings = to_earnings_reports(market.earnings)
    chains = to_option_quotes(market.option_chains)
    target_reports = [r for r in earnings if r.role == "target"]
    assert len(target_reports) == 16

    ramp = ContinuousVolRamp()
    kelly = KellyStructureOptimizer(KellyConfig(p_null=0.30, n_grid_points=101))

    for rep in target_reports:
        ctx_full = build_event_context(
            bars,
            earnings,
            chains,
            target_event_id=rep.event_id,
            cv_mode="pit",
            risk_free_rate_decimal=market.config.risk_free_rate,
        )
        entry_d = ctx_full.entry_date

        # (a) Truncating daily_bars to <= entry_date MUST be bit-for-bit identical
        bars_trunc = tuple(b for b in bars if b.trade_date <= entry_d)
        ctx_bar_trunc = build_event_context(
            bars_trunc,
            earnings,
            chains,
            target_event_id=rep.event_id,
            cv_mode="pit",
            risk_free_rate_decimal=market.config.risk_free_rate,
        )
        assert ctx_bar_trunc == ctx_full
        assert ramp.decide(ctx_bar_trunc) == ramp.decide(ctx_full)
        assert kelly.decide(ctx_bar_trunc) == kelly.decide(ctx_full)

        # (b) Duplicate post-entry bars must NOT crash cv_mode == "pit"
        post_bars = [b for b in bars if b.ticker == rep.ticker and b.trade_date > entry_d]
        if post_bars:
            bars_dup_post = bars + (post_bars[0],)
            ctx_dup_post = build_event_context(
                bars_dup_post,
                earnings,
                chains,
                target_event_id=rep.event_id,
                cv_mode="pit",
                risk_free_rate_decimal=market.config.risk_free_rate,
            )
            assert ctx_dup_post == ctx_full

        # (c) True live production: truncate BOTH daily_bars and option_chains to <= entry_date
        chains_trunc = tuple(q for q in chains if q.quote_date <= entry_d)
        ctx_live = build_event_context(
            bars_trunc,
            earnings,
            chains_trunc,
            target_event_id=rep.event_id,
            cv_mode="pit",
            risk_free_rate_decimal=market.config.risk_free_rate,
        )
        assert ctx_live.entry_date == entry_d
        assert ctx_live.entry_date < ctx_live.exit_date <= ctx_live.expiration_date
        assert ctx_live.training_observations == ctx_full.training_observations
        assert ctx_live.peer_reports == ctx_full.peer_reports
        assert ramp.decide(ctx_live) == ramp.decide(ctx_full)
        live_kelly_dec = kelly.decide(ctx_live)
        assert math.isfinite(live_kelly_dec.ce_log_wealth_bps)


def test_p_null_boundary_invariance_to_zero_weight_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.strategy.kelly_optimizer as kelly_mod
    from src.models.ensemble import build_signal_forecast as real_build_signal_forecast

    # Cold Gate #2 exact p_null == 1.0 counterexample:
    # rich iv=1.20, 25% half-spread, exit_dte=6, $100k bankroll, x=0.0 vs x=50.0
    entry_date = date(2025, 7, 7)
    exit_date = date(2025, 7, 8)
    exp_date = date(2025, 7, 14)  # exit_dte = 6
    spot = 100.0
    iv30 = 0.45
    dte = (exp_date - entry_date).days  # 7

    closes = [100.0 * math.exp(0.015 * ((-1) ** i)) for i in range(25)]
    closes[-1] = spot
    bars = tuple(
        DailyBar(
            ticker="INV",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )
    strikes = [65.0, 75.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 125.0, 135.0]
    chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, dte / 365.0, 0.045, 1.20, opt))
            hs = mid * 0.25
            chain.append(
                OptionQuote(
                    ticker="INV",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=max(0.0, mid - hs),
                    ask_per_share=mid + hs,
                    iv_decimal=1.20,
                    underlying_spot_per_share=spot,
                    dte_calendar=dte,
                )
            )

    ctx = EventContext(
        event_id="INV_2025Q2",
        ticker="INV",
        fiscal_quarter="2025Q2",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(chain),
        peer_reports=(),
        training_observations=(),
        bankroll_dollars=100_000.0,
    )

    opt_null = KellyStructureOptimizer(
        KellyConfig(p_null=1.0, min_edge_bps=0.0, n_grid_points=101)
    )
    d_x0 = opt_null.decide(ctx, override_signal_x=0.0)
    d_x50 = opt_null.decide(ctx, override_signal_x=50.0)

    assert d_x0.structure_name == d_x50.structure_name
    assert d_x0.quantity_units == d_x50.quantity_units
    assert d_x0.legs == d_x50.legs
    assert math.isclose(
        d_x0.ce_log_wealth_bps, d_x50.ce_log_wealth_bps, rel_tol=1e-12, abs_tol=1e-12
    )
    assert math.isclose(
        d_x0.expected_pnl_dollars, d_x50.expected_pnl_dollars, rel_tol=1e-12, abs_tol=1e-12
    )

    # Symmetrically: p_null == 0.0 MUST be invariant to null_scale
    opt_nig = KellyStructureOptimizer(KellyConfig(p_null=0.0, min_edge_bps=0.0, n_grid_points=101))
    d_base = opt_nig.decide(ctx, override_signal_x=1.5)

    def _huge_null_forecast(*args: object, **kwargs: object) -> object:
        f, v = real_build_signal_forecast(*args, **kwargs)  # type: ignore[arg-type]
        return replace(f, null_scale=5.0), v

    monkeypatch.setattr(kelly_mod, "build_signal_forecast", _huge_null_forecast)
    d_huge_null = opt_nig.decide(ctx, override_signal_x=1.5)

    assert d_base.structure_name == d_huge_null.structure_name
    assert d_base.quantity_units == d_huge_null.quantity_units
    assert d_base.legs == d_huge_null.legs
    assert math.isclose(
        d_base.ce_log_wealth_bps, d_huge_null.ce_log_wealth_bps, rel_tol=1e-12, abs_tol=1e-12
    )
    assert math.isclose(
        d_base.expected_pnl_dollars,
        d_huge_null.expected_pnl_dollars,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_numerical_domain_and_overflow_guards_cold_gate_2() -> None:
    from src.models.ensemble import build_signal_forecast
    from src.strategy.continuous_vol_ramp import (
        index_entry_chain_by_strike,
        select_directional_strike,
    )

    entry_date = date(2025, 8, 4)
    exit_date = date(2025, 8, 5)
    exp_date = date(2025, 8, 8)
    spot = 100.0
    iv30 = 0.40
    dte = (exp_date - entry_date).days

    closes = [100.0 * math.exp(0.012 * ((-1) ** i)) for i in range(25)]
    closes[-1] = spot
    bars = tuple(
        DailyBar(
            ticker="OVF",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )

    # (1) bid = ask = 0 ATM straddle -> implied_move == 0
    strikes = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    zero_atm_chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            if k == 100.0:
                bid, ask = 0.0, 0.0
            else:
                mid = float(bs_price(spot, k, dte / 365.0, 0.045, 0.60, opt))
                bid, ask = max(0.0, mid * 0.95), mid * 1.05
            zero_atm_chain.append(
                OptionQuote(
                    ticker="OVF",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=0.60,
                    underlying_spot_per_share=spot,
                    dte_calendar=dte,
                )
            )

    ctx_zero_atm = EventContext(
        event_id="OVF_ZERO_ATM",
        ticker="OVF",
        fiscal_quarter="2025Q2",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(zero_atm_chain),
        peer_reports=(),
        training_observations=(),
    )
    forecast, vol_est = build_signal_forecast(ctx_zero_atm)
    assert vol_est.valid is False
    assert vol_est.skip_reason == "implied_move <= 0"
    assert forecast.stretch_rv20 >= 1e-6

    ramp_dec = ContinuousVolRamp().decide(ctx_zero_atm)
    assert ramp_dec.structure_name == "NO_TRADE"
    assert "implied_move <= 0" in ramp_dec.rationale

    kelly_zero_dec = KellyStructureOptimizer(
        KellyConfig(p_null=0.30, n_grid_points=51)
    ).decide(ctx_zero_atm)
    assert math.isfinite(kelly_zero_dec.ce_log_wealth_bps)

    # (2) Extreme zero-max-loss credit arbitrage with kelly_fraction=1.0 & huge credit/bankroll
    huge_arb_chain: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            if opt == "call" and k == 100.0:
                bid, ask = 0.05, 0.10
            elif opt == "call" and k > 100.0:
                bid, ask = 500.0, 501.0
            else:
                mid = float(bs_price(spot, k, dte / 365.0, 0.045, 0.60, opt))
                bid, ask = max(0.0, mid * 0.95), max(0.02, mid * 1.05)
            huge_arb_chain.append(
                OptionQuote(
                    ticker="OVF",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=0.60,
                    underlying_spot_per_share=spot,
                    dte_calendar=dte,
                )
            )
    ctx_huge_arb = EventContext(
        event_id="OVF_HUGE_ARB",
        ticker="OVF",
        fiscal_quarter="2025Q2",
        report_date=entry_date,
        report_session="AMC",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(huge_arb_chain),
        peer_reports=(),
        training_observations=(),
        bankroll_dollars=10.0,
    )
    opt_full = KellyStructureOptimizer(
        KellyConfig(p_null=0.30, kelly_fraction=1.0, max_units_cap=200, n_grid_points=51)
    )
    arb_dec = opt_full.decide(ctx_huge_arb)
    assert math.isfinite(arb_dec.ce_log_wealth_bps)
    assert math.isfinite(arb_dec.expected_pnl_dollars)
    if arb_dec.structure_name != "NO_TRADE":
        assert audit_structure_risk(
            arb_dec.legs,
            max_risk_cap_dollars=ctx_huge_arb.max_risk_cap_dollars,
            commission_per_contract_dollars=ctx_huge_arb.commission_per_contract_dollars,
            strict=True,
        ).accepted

    # (3) Huge implied_move_decimal = 1000.0 in select_directional_strike without OverflowError
    calls, puts = index_entry_chain_by_strike(zero_atm_chain)
    k_up = select_directional_strike(calls, spot, 1000.0, +0.5, strictly_above=100.0)
    k_dn = select_directional_strike(puts, spot, 1000.0, -0.5, strictly_below=100.0)
    assert k_up == 115.0
    assert k_dn == 85.0


def test_historical_zero_atm_straddle_does_not_crash_subsequent_contexts() -> None:
    """Zero-priced historical ATM straddles map to None rather than crashing subsequent quarters."""
    m = generate_market(GeneratorConfig(world="world_a_full", n_quarters=3, seed=7))
    bars = to_daily_bars(m.daily_bars)
    earnings = to_earnings_reports(m.earnings)
    chains = to_option_quotes(m.option_chains)
    targets = [r for r in earnings if r.role == "target"]

    q1_ctx = build_event_context(
        bars,
        earnings,
        chains,
        target_event_id=targets[0].event_id,
        cv_mode="pit",
    )
    q1_atm = min(
        {q.strike_per_share for q in q1_ctx.entry_chain},
        key=lambda k: (abs(k - q1_ctx.entry_spot_per_share), k),
    )
    chains_zero_q1 = tuple(
        replace(q, bid_per_share=0.0, ask_per_share=0.0)
        if (
            q.ticker == targets[0].ticker
            and q.snapshot == "entry"
            and q.quote_date == q1_ctx.entry_date
            and q.strike_per_share == q1_atm
        )
        else q
        for q in chains
    )

    for mode in ("pit", "loo", "full_in_sample"):
        ctx_q2 = build_event_context(
            bars,
            earnings,
            chains_zero_q1,
            target_event_id=targets[1].event_id,
            cv_mode=mode,
        )
        obs_by_id = {obs.event_id: obs for obs in ctx_q2.training_observations}
        assert targets[0].event_id in obs_by_id
        assert obs_by_id[targets[0].event_id].entry_implied_move_decimal is None


# ---------------------------------------------------------------------------
# 8. Swarm Adversarial Ratchets: Efficiency Theorem, Martingale & VNM CRRA
# ---------------------------------------------------------------------------


def _build_fair_bs_ctx(
    *,
    spot: float,
    dte_entry: int,
    dte_exit: int,
    sigma_event: float,
    sigma_diff: float,
    rel_half_spread: float,
    risk_free_rate: float,
) -> EventContext:
    entry_date = date(2025, 7, 15)
    exit_date = entry_date + timedelta(days=max(1, dte_entry - dte_exit))
    exp_date = entry_date + timedelta(days=dte_entry)
    t_w = dte_entry / 365.0
    t_30 = 30.0 / 365.0
    iv_w = math.sqrt((sigma_event**2 + (sigma_diff**2) * t_w) / t_w)
    iv30 = math.sqrt((sigma_event**2 + (sigma_diff**2) * t_30) / t_30)

    daily_step = sigma_diff / math.sqrt(252.0)
    closes = [spot * math.exp(daily_step * (0.5 if i % 2 == 0 else -0.5)) for i in range(25)]
    scale = spot / closes[-1]
    closes = [c * scale for c in closes]
    bars = tuple(
        DailyBar(
            ticker="EFF",
            trade_date=entry_date - timedelta(days=len(closes) - 1 - idx),
            open_per_share=c,
            high_per_share=c * 1.01,
            low_per_share=c * 0.99,
            close_per_share=c,
            volume_shares=1_000_000,
            iv30_decimal=iv30,
        )
        for idx, c in enumerate(closes)
    )

    step = 5.0 if spot >= 200.0 else (2.5 if spot >= 50.0 else 1.0)
    k_atm = max(step, round(spot / step) * step)
    strikes = [round(k_atm + i * step, 4) for i in range(-9, 10) if (k_atm + i * step) > 0.0]
    quotes: list[OptionQuote] = []
    for k in strikes:
        for opt in ("call", "put"):
            mid = float(bs_price(spot, k, t_w, risk_free_rate, iv_w, opt))
            hs = max(0.01, mid * rel_half_spread)
            bid = max(0.0, round(mid - hs, 4))
            ask = max(0.01, bid + 1e-4, round(mid + hs, 4))
            quotes.append(
                OptionQuote(
                    ticker="EFF",
                    quote_date=entry_date,
                    expiration_date=exp_date,
                    snapshot="entry",
                    option_type=opt,
                    strike_per_share=k,
                    bid_per_share=bid,
                    ask_per_share=ask,
                    iv_decimal=round(iv_w, 6),
                    underlying_spot_per_share=spot,
                    dte_calendar=dte_entry,
                )
            )
    return EventContext(
        event_id="EFF_FAIR_BS",
        ticker="EFF",
        fiscal_quarter="2025Q3",
        report_date=entry_date if dte_entry - dte_exit == 1 else exit_date,
        report_session="AMC" if dte_entry - dte_exit == 1 else "BMO",
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=exp_date,
        entry_spot_per_share=spot,
        entry_iv30_decimal=iv30,
        price_history=bars,
        entry_chain=tuple(quotes),
        peer_reports=(),
        training_observations=(),
        risk_free_rate_decimal=risk_free_rate,
    )


@given(
    spot=st.floats(min_value=25.0, max_value=450.0, allow_nan=False, allow_infinity=False),
    dte_entry=st.sampled_from((1, 2, 3, 5, 10)),
    zero_exit=st.booleans(),
    sigma_event=st.floats(
        min_value=0.03, max_value=0.15, allow_nan=False, allow_infinity=False
    ),
    sigma_diff=st.floats(min_value=0.20, max_value=0.60, allow_nan=False, allow_infinity=False),
    rel_half_spread=st.floats(
        min_value=0.0025, max_value=0.05, allow_nan=False, allow_infinity=False
    ),
    risk_free_rate=st.floats(min_value=0.0, max_value=0.06, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100, deadline=None)
def test_no_trade_under_efficiency_theorem_hypothesis(
    spot: float,
    dte_entry: int,
    zero_exit: bool,
    sigma_event: float,
    sigma_diff: float,
    rel_half_spread: float,
    risk_free_rate: float,
) -> None:
    """No-Trade-Under-Efficiency: p_null=1.0 on fair flat BS chains returns NO_TRADE."""
    dte_exit = 0 if (zero_exit or dte_entry == 1) else dte_entry - 1
    ctx = _build_fair_bs_ctx(
        spot=spot,
        dte_entry=dte_entry,
        dte_exit=dte_exit,
        sigma_event=sigma_event,
        sigma_diff=sigma_diff,
        rel_half_spread=rel_half_spread,
        risk_free_rate=risk_free_rate,
    )
    opt = KellyStructureOptimizer(KellyConfig(p_null=1.0, n_grid_points=101))
    dec = opt.decide(ctx)
    assert dec.structure_name == "NO_TRADE"


def test_no_trade_under_efficiency_world_d_and_gamma1() -> None:
    """Both gamma=1.0 and gamma=2.0 return 0/16 trades at p_null=1.0 across World D."""
    m = generate_market(GeneratorConfig(world="world_d_efficient_null", n_quarters=16, seed=42))
    bars = to_daily_bars(m.daily_bars)
    earns = to_earnings_reports(m.earnings)
    chains = to_option_quotes(m.option_chains)
    targets = [r for r in earns if r.role == "target"]

    for gamma in (1.0, 2.0):
        opt = KellyStructureOptimizer(KellyConfig(p_null=1.0, risk_aversion_gamma=gamma))
        for r in targets:
            ctx = build_event_context(
                bars, earns, chains, target_event_id=r.event_id, cv_mode="pit"
            )
            dec = opt.decide(ctx)
            assert dec.structure_name == "NO_TRADE", (
                f"Expected NO_TRADE at p_null=1.0 (gamma={gamma}) on {r.event_id}, "
                f"got {dec.structure_name} ({dec.ce_log_wealth_bps:.2f} bps)"
            )


def test_martingale_drift_and_vnm_crra_mixture_ratchet() -> None:
    """Verify exact martingale centering (<1e-4) and exact VNM CRRA probability linearity."""
    from src.strategy.kelly_optimizer import (
        _build_market_null_log_return_grid,
        _build_nig_log_return_grid,
        _mixture_ce_log_wealth,
    )

    u = (np.arange(201, dtype=np.float64) + 0.5) / 201.0
    for df in (2.5, 4.0, 20.0):
        for scale in (0.04, 0.08):
            for r_f in (0.0, 0.05):
                for entry_dte, exit_dte in ((2, 1), (4, 1), (1, 0)):
                    dt_hold = (entry_dte - exit_dte) / 365.0
                    fcast = SignalForecast(
                        rv20_annualized_decimal=0.35,
                        rv20_sample_count=20,
                        weekly_atm_iv_decimal=0.80,
                        stretch_rv20=3.0,
                        peer_signal_x=0.0,
                        nig_mean=0.0,
                        nig_scale=scale,
                        nig_df=df,
                        kappa_n=10.0,
                        n_train_events=6,
                        p_null=0.30,
                        null_scale=0.0684,
                        null_df=10.0,
                    )
                    r_nig = _build_nig_log_return_grid(
                        fcast,
                        u,
                        risk_free_rate_decimal=r_f,
                        dt_hold=dt_hold,
                        log_return_clip=4.0,
                    )
                    target_fwd = math.exp(r_f * dt_hold)
                    assert abs(float(np.mean(np.exp(r_nig))) - target_fwd) < 1e-4

                    ctx = _build_fair_bs_ctx(
                        spot=100.0,
                        dte_entry=entry_dte,
                        dte_exit=exit_dte,
                        sigma_event=scale,
                        sigma_diff=0.35,
                        rel_half_spread=0.025,
                        risk_free_rate=r_f,
                    )
                    smile = fit_entry_smile(
                        ctx.entry_chain, ctx.entry_spot_per_share, ctx.entry_iv30_decimal
                    )
                    r_null = _build_market_null_log_return_grid(
                        smile,
                        u,
                        entry_dte_calendar=entry_dte,
                        exit_dte_calendar=exit_dte,
                        risk_free_rate_decimal=r_f,
                        log_return_clip=4.0,
                    )
                    assert abs(float(np.mean(np.exp(r_null))) - target_fwd) < 1e-4

    # Exact VNM probability-linear CRRA mixture checks across gammas
    w_nig_arr = np.array([0.75, 0.95, 1.10, 1.35], dtype=np.float64)
    w_null_arr = np.array([0.85, 0.98, 1.02, 1.18], dtype=np.float64)
    w_n, w_0 = 0.70, 0.30
    ce_log = _mixture_ce_log_wealth(
        w_nig_arr, w_null_arr, w_nig=w_n, w_null=w_0, risk_aversion_gamma=1.0
    )
    ce_near = _mixture_ce_log_wealth(
        w_nig_arr, w_null_arr, w_nig=w_n, w_null=w_0, risk_aversion_gamma=1.0 + 1e-7
    )
    assert math.isclose(ce_log, ce_near, rel_tol=1e-5, abs_tol=1e-7)

    for g in (1.5, 2.0, 3.0):
        got = _mixture_ce_log_wealth(
            w_nig_arr, w_null_arr, w_nig=w_n, w_null=w_0, risk_aversion_gamma=g
        )
        eu = w_n * float(np.mean(w_nig_arr ** (1.0 - g))) + w_0 * float(
            np.mean(w_null_arr ** (1.0 - g))
        )
        expected = math.log(eu ** (1.0 / (1.0 - g)))
        assert math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Brute-force vs binary search equivalence under VNM CRRA (gamma=2.0, p_null=0.30)
    from src.pricing import price_exit_option_grid
    from src.risk import evaluate_mark_to_market_pnl_grid, scale_legs_to_risk_cap
    from src.strategy.kelly_optimizer import _WEALTH_DOMAIN_FLOOR

    mkt = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars_a = to_daily_bars(mkt.daily_bars)
    earns_a = to_earnings_reports(mkt.earnings)
    chains_a = to_option_quotes(mkt.option_chains)
    last_target = [r for r in earns_a if r.role == "target"][-1]
    ctx_a = build_event_context(bars_a, earns_a, chains_a, target_event_id=last_target.event_id)
    cfg_vnm = KellyConfig(p_null=0.30, risk_aversion_gamma=2.0, n_grid_points=51, min_edge_bps=0.0)
    fcast_a, evals_a = KellyStructureOptimizer(cfg_vnm).evaluate_all_structures(
        ctx_a, override_signal_x=2.0
    )
    active_ev = next(e for e in evals_a if e.rejected_reason is None and e.optimal_units > 0)
    smile_a = fit_entry_smile(
        ctx_a.entry_chain, ctx_a.entry_spot_per_share, ctx_a.entry_iv30_decimal
    )
    u51 = (np.arange(51, dtype=np.float64) + 0.5) / 51.0
    dt_a = (ctx_a.entry_dte_calendar - ctx_a.exit_dte_calendar) / 365.0
    rnig_a = _build_nig_log_return_grid(
        fcast_a, u51, risk_free_rate_decimal=ctx_a.risk_free_rate_decimal,
        dt_hold=dt_a, log_return_clip=cfg_vnm.log_return_clip,
    )
    rnull_a = _build_market_null_log_return_grid(
        smile_a, u51, entry_dte_calendar=ctx_a.entry_dte_calendar,
        exit_dte_calendar=ctx_a.exit_dte_calendar,
        risk_free_rate_decimal=ctx_a.risk_free_rate_decimal,
        log_return_clip=cfg_vnm.log_return_clip,
    )
    snig_a = ctx_a.entry_spot_per_share * np.exp(rnig_a)
    snull_a = ctx_a.entry_spot_per_share * np.exp(rnull_a)
    pnl_nig_a = evaluate_mark_to_market_pnl_grid(
        active_ev.unit_legs,
        np.vstack([
            price_exit_option_grid(
                smile_a, leg.option_type, leg.strike_per_share, snig_a,
                ctx_a.exit_dte_calendar, ctx_a.risk_free_rate_decimal,
            )[0]
            for leg in active_ev.unit_legs
        ]),
        np.vstack([
            price_exit_option_grid(
                smile_a, leg.option_type, leg.strike_per_share, snig_a,
                ctx_a.exit_dte_calendar, ctx_a.risk_free_rate_decimal,
            )[1]
            for leg in active_ev.unit_legs
        ]),
        commission_per_contract_dollars=ctx_a.commission_per_contract_dollars,
    )
    pnl_null_a = evaluate_mark_to_market_pnl_grid(
        active_ev.unit_legs,
        np.vstack([
            price_exit_option_grid(
                smile_a, leg.option_type, leg.strike_per_share, snull_a,
                ctx_a.exit_dte_calendar, ctx_a.risk_free_rate_decimal,
            )[0]
            for leg in active_ev.unit_legs
        ]),
        np.vstack([
            price_exit_option_grid(
                smile_a, leg.option_type, leg.strike_per_share, snull_a,
                ctx_a.exit_dte_calendar, ctx_a.risk_free_rate_decimal,
            )[1]
            for leg in active_ev.unit_legs
        ]),
        commission_per_contract_dollars=ctx_a.commission_per_contract_dollars,
    )
    q_cap_a = scale_legs_to_risk_cap(
        active_ev.unit_legs,
        max_risk_cap_dollars=ctx_a.max_risk_cap_dollars,
        commission_per_contract_dollars=ctx_a.commission_per_contract_dollars,
    )
    sleeve_a = cfg_vnm.kelly_fraction * ctx_a.bankroll_dollars
    best_q_bf, best_g_bf = 0, 0.0
    for q_cand in range(1, min(q_cap_a, cfg_vnm.max_units_cap) + 1):
        wn = 1.0 + q_cand * pnl_nig_a / sleeve_a
        w0 = 1.0 + q_cand * pnl_null_a / sleeve_a
        if float(np.min(wn)) <= _WEALTH_DOMAIN_FLOOR or float(np.min(w0)) <= _WEALTH_DOMAIN_FLOOR:
            continue
        g_cand = cfg_vnm.kelly_fraction * _mixture_ce_log_wealth(
            wn, w0, w_nig=0.70, w_null=0.30, risk_aversion_gamma=2.0
        )
        if g_cand > best_g_bf:
            best_g_bf, best_q_bf = g_cand, q_cand
    assert active_ev.optimal_units == best_q_bf
    assert math.isclose(
        active_ev.ce_log_wealth_bps, 10_000.0 * math.expm1(best_g_bf), rel_tol=1e-10
    )


def test_swarm_counterexample_ratchets() -> None:
    """Regression ratchets for Probe 1 (scenario 403) and Probe 3 (idx 360) bugs."""
    # Probe 1 seed=1001 scenario 403: two OTM calls must stay bounded after smile degradation
    entry_d = date(2025, 5, 12)
    exp_d = date(2025, 5, 17)
    spot_403 = 18.6923
    otm_calls = (
        OptionQuote(
            ticker="SMILE",
            quote_date=entry_d,
            expiration_date=exp_d,
            snapshot="entry",
            option_type="call",
            strike_per_share=34.0753,
            bid_per_share=0.05,
            ask_per_share=0.09,
            iv_decimal=0.8312,
            underlying_spot_per_share=spot_403,
            dte_calendar=5,
        ),
        OptionQuote(
            ticker="SMILE",
            quote_date=entry_d,
            expiration_date=exp_d,
            snapshot="entry",
            option_type="call",
            strike_per_share=51.4673,
            bid_per_share=0.01,
            ask_per_share=0.03,
            iv_decimal=1.3325,
            underlying_spot_per_share=spot_403,
            dte_calendar=5,
        ),
    )
    smile_403 = fit_entry_smile(otm_calls, spot_403, 0.50)
    assert abs(smile_403.skew_rel_a) <= 2.5
    assert abs(smile_403.curv_rel_b) <= 6.0

    # Probe 3 seed=3003 idx 360: single-sided 1-call and 1-put chains -> NO_TRADE
    base_ctx = _build_fair_bs_ctx(
        spot=100.0,
        dte_entry=4,
        dte_exit=3,
        sigma_event=0.136823,
        sigma_diff=0.711115,
        rel_half_spread=0.025,
        risk_free_rate=0.045,
    )
    ramp = ContinuousVolRamp()
    kelly = KellyStructureOptimizer(KellyConfig(p_null=0.30))
    for opt_side in ("call", "put"):
        single_quote = next(q for q in base_ctx.entry_chain if q.option_type == opt_side)
        single_ctx = replace(base_ctx, entry_chain=(single_quote,))
        assert ramp.decide(single_ctx).structure_name == "NO_TRADE"
        assert kelly.decide(single_ctx).structure_name == "NO_TRADE"
