"""Offline test suite for Slice 1: schemas, 4-world DGP, and forensics loader."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.forensics_loader import (
    load_and_audit_csv_dir,
    load_and_audit_market,
    to_daily_bars,
    to_earnings_reports,
    to_option_quotes,
)
from src.schemas import (
    AuditCode,
    DailyBar,
    EarningsReport,
    EventContext,
    HistoricalEventRecord,
    OptionLeg,
    OptionQuote,
    SignalForecast,
    TradeDecision,
    WorldName,
    is_announcement_public,
)
from src.sim.market_generator import (
    UNCONDITIONAL_JUMP_STD,
    WORLD_PRESETS,
    GeneratorConfig,
    generate_market,
    write_market_csvs,
)

ALL_WORLDS: tuple[WorldName, ...] = (
    "world_a_full",
    "world_b_broken_peer",
    "world_c_fair_vol",
    "world_d_efficient_null",
)


# ---------------------------------------------------------------------------
# 1. Corrupted DGP forensics regression ratchet across all 4 worlds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", ALL_WORLDS)
def test_corrupted_dgp_forensics_ratchet_all_worlds(world: WorldName) -> None:
    cfg = GeneratorConfig(world=world, n_quarters=16, seed=42)
    pristine = generate_market(cfg, corrupt=False)
    corrupted = generate_market(cfg, corrupt=True)
    manifest = corrupted.manifest
    assert manifest is not None

    # Verify manifest.split_date is never a TARGET event or quote date
    target_earnings = pristine.earnings.loc[pristine.earnings["ticker"] == "TARGET"]
    target_chains = pristine.option_chains.loc[pristine.option_chains["ticker"] == "TARGET"]
    assert manifest.split_date not in set(target_earnings["report_date"])
    assert manifest.split_date not in set(target_chains["quote_date"])
    assert manifest.split_date not in set(target_chains["expiration_date"])

    result = load_and_audit_market(
        corrupted.daily_bars,
        corrupted.earnings,
        corrupted.option_chains,
    )

    emitted_codes = {issue.code for issue in result.audit_issues}
    expected_codes = {
        AuditCode.DUPLICATE_BAR,
        AuditCode.MISSING_TRADING_DAY,
        AuditCode.UNADJUSTED_SPLIT,
        AuditCode.PRESPLIT_ROUNDING_TIE,
        AuditCode.TICKER_RENAME,
    }
    assert emitted_codes == expected_codes

    for issue in result.audit_issues:
        assert issue.affected_rows > 0
        assert issue.detection_rule.strip()
        assert issue.deterministic_fix.strip()

    # Exact affected_rows verification
    dup_issues = [i for i in result.audit_issues if i.code == AuditCode.DUPLICATE_BAR]
    assert len(dup_issues) == 1 and dup_issues[0].affected_rows == 1

    miss_issues = [i for i in result.audit_issues if i.code == AuditCode.MISSING_TRADING_DAY]
    assert len(miss_issues) == 1 and miss_issues[0].affected_rows == 1
    assert result.missing_dates_by_ticker == {"TARGET": (manifest.missing_date,)}

    # Dropped missing day remains absent (proving zero forward-fill)
    repaired_target_dates = set(
        result.daily_bars.loc[result.daily_bars["ticker"] == "TARGET", "trade_date"]
    )
    assert manifest.missing_date not in repaired_target_dates
    assert result.quarantined_quotes.empty

    # Compare repaired daily_bars against pristine on all present days
    pristine_bars_present = (
        pristine.daily_bars.loc[
            ~(
                (pristine.daily_bars["ticker"] == manifest.missing_ticker)
                & (pristine.daily_bars["trade_date"] == manifest.missing_date)
            )
        ]
        .sort_values(["ticker", "trade_date"])
        .reset_index(drop=True)
    )
    repaired_bars_sorted = result.daily_bars.sort_values(["ticker", "trade_date"]).reset_index(
        drop=True
    )
    pd.testing.assert_frame_equal(
        repaired_bars_sorted,
        pristine_bars_present,
        rtol=1e-9,
        atol=1e-9,
    )

    # Compare repaired earnings against pristine ground truth
    pd.testing.assert_frame_equal(
        result.earnings.sort_values(["event_id", "ticker"]).reset_index(drop=True),
        pristine.earnings.sort_values(["event_id", "ticker"]).reset_index(drop=True),
        rtol=1e-9,
        atol=1e-9,
    )

    # Compare repaired option_chains against pristine ground truth
    sort_cols = ["event_id", "ticker", "quote_date", "snapshot", "option_type", "strike"]
    pd.testing.assert_frame_equal(
        result.option_chains.sort_values(sort_cols).reset_index(drop=True),
        pristine.option_chains.sort_values(sort_cols).reset_index(drop=True),
        rtol=1e-9,
        atol=1e-9,
    )

    # Verify typed schema converters pass cleanly on repaired tables
    bars_typed = to_daily_bars(result.daily_bars)
    earnings_typed = to_earnings_reports(result.earnings)
    quotes_typed = to_option_quotes(result.option_chains)
    assert len(bars_typed) == len(result.daily_bars)
    assert len(earnings_typed) == len(result.earnings)
    assert len(quotes_typed) == len(result.option_chains)


# ---------------------------------------------------------------------------
# 2. Pristine forward zero-false-positive ratchet (all 4 worlds + OOS seeds)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", ALL_WORLDS)
@pytest.mark.parametrize("seed", [42, 101, 202])
def test_pristine_zero_false_positives(world: WorldName, seed: int) -> None:
    market = generate_market(GeneratorConfig(world=world, n_quarters=16, seed=seed), corrupt=False)
    result = load_and_audit_market(market.daily_bars, market.earnings, market.option_chains)

    assert result.audit_issues == []
    assert result.quarantined_quotes.empty
    assert result.missing_dates_by_ticker == {}
    pd.testing.assert_frame_equal(result.daily_bars, market.daily_bars)
    pd.testing.assert_frame_equal(result.earnings, market.earnings)
    pd.testing.assert_frame_equal(result.option_chains, market.option_chains)


# ---------------------------------------------------------------------------
# 3. CSV round-trip test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("corrupt", [False, True])
def test_csv_round_trip(tmp_path: Path, corrupt: bool) -> None:
    cfg = GeneratorConfig(world="world_a_full", n_quarters=16, seed=42)
    market = generate_market(cfg, corrupt=corrupt)
    write_market_csvs(market, tmp_path)

    csv_result = load_and_audit_csv_dir(tmp_path)
    mem_result = load_and_audit_market(market.daily_bars, market.earnings, market.option_chains)

    assert [i.code for i in csv_result.audit_issues] == [i.code for i in mem_result.audit_issues]
    assert csv_result.missing_dates_by_ticker == mem_result.missing_dates_by_ticker
    pd.testing.assert_frame_equal(
        csv_result.daily_bars, mem_result.daily_bars, rtol=1e-9, atol=1e-9
    )
    pd.testing.assert_frame_equal(csv_result.earnings, mem_result.earnings, rtol=1e-9, atol=1e-9)
    pd.testing.assert_frame_equal(
        csv_result.option_chains, mem_result.option_chains, rtol=1e-9, atol=1e-9
    )


# ---------------------------------------------------------------------------
# 4. Negative / fail-loud tests
# ---------------------------------------------------------------------------


def test_crossed_quote_quarantined_never_swapped() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    chains = market.option_chains.copy()
    orig_bid = float(chains.at[0, "bid"])
    orig_ask = float(chains.at[0, "ask"])
    # Force crossed quote: bid > ask
    chains.at[0, "bid"] = orig_ask + 1.50
    chains.at[0, "ask"] = orig_bid

    result = load_and_audit_market(market.daily_bars, market.earnings, chains)
    crossed_issues = [i for i in result.audit_issues if i.code == AuditCode.CROSSED_QUOTE]
    assert len(crossed_issues) == 1
    assert crossed_issues[0].affected_rows == 1
    assert len(result.quarantined_quotes) == 1
    # Verify quarantined row was NOT swapped
    assert float(result.quarantined_quotes.at[0, "bid"]) == orig_ask + 1.50
    assert float(result.quarantined_quotes.at[0, "ask"]) == orig_bid
    assert len(result.option_chains) == len(chains) - 1


def test_conflicting_duplicate_bar_raises_value_error() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars = market.daily_bars.copy()
    conflict_row = bars.iloc[[0]].copy()
    conflict_row["close"] = float(conflict_row["close"].iloc[0]) + 0.50
    conflict_row["high"] = max(
        float(conflict_row["high"].iloc[0]), float(conflict_row["close"].iloc[0])
    )
    bars = pd.concat([bars, conflict_row], ignore_index=True)

    with pytest.raises(ValueError, match="Conflicting non-identical duplicate"):
        load_and_audit_market(bars, market.earnings, market.option_chains)


def test_large_spot_mismatch_raises_value_error_loudly() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    chains = market.option_chains.copy()
    chains.at[0, "underlying_spot"] = float(chains.at[0, "underlying_spot"]) + 20.0

    with pytest.raises(ValueError, match="exceeds tolerance"):
        load_and_audit_market(market.daily_bars, market.earnings, chains)

    chains_nan = market.option_chains.copy()
    chains_nan.at[0, "underlying_spot"] = float("nan")
    with pytest.raises(ValueError, match="exceeds tolerance"):
        load_and_audit_market(market.daily_bars, market.earnings, chains_nan)


def test_ambiguous_multi_ticker_rename_raises_value_error() -> None:
    market = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=42))
    bars = market.daily_bars.copy()
    target_dates = sorted(bars.loc[bars["ticker"] == "TARGET", "trade_date"].unique())
    mid_date = target_dates[len(target_dates) // 2]

    # Create 1-to-2 ambiguity: TARGET_OLD ends at mid_date - 1; two tickers start at mid_date
    pre_mask = (bars["ticker"] == "TARGET") & (bars["trade_date"] < mid_date)
    bars.loc[pre_mask, "ticker"] = "TARGET_OLD"
    clone_new = bars.loc[(bars["ticker"] == "TARGET") & (bars["trade_date"] >= mid_date)].copy()
    clone_new["ticker"] = "TARGET_CLONE"
    bars_1_to_2 = pd.concat([bars, clone_new], ignore_index=True)

    with pytest.raises(ValueError, match="Ambiguous ticker rename"):
        load_and_audit_market(bars_1_to_2, market.earnings, market.option_chains)

    # Create 2-to-1 ambiguity: two tickers end at mid_date - 1; TARGET starts at mid_date
    clone_old = bars.loc[bars["ticker"] == "TARGET_OLD"].copy()
    clone_old["ticker"] = "TARGET_OLD_2"
    bars_2_to_1 = pd.concat([bars, clone_old], ignore_index=True)

    with pytest.raises(ValueError, match="Ambiguous ticker rename"):
        load_and_audit_market(bars_2_to_1, market.earnings, market.option_chains)


# ---------------------------------------------------------------------------
# 5. Schema & PIT guard tests
# ---------------------------------------------------------------------------


def test_daily_bar_guards() -> None:
    bar_no_iv = DailyBar(
        ticker="TARGET",
        trade_date=date(2024, 1, 2),
        open_per_share=100.0,
        high_per_share=105.0,
        low_per_share=98.0,
        close_per_share=102.0,
        volume_shares=1_000_000,
        iv30_decimal=None,
    )
    assert bar_no_iv.iv30_decimal is None

    with pytest.raises(ValueError, match="iv30_decimal"):
        DailyBar(
            ticker="TARGET",
            trade_date=date(2024, 1, 2),
            open_per_share=100.0,
            high_per_share=105.0,
            low_per_share=98.0,
            close_per_share=102.0,
            volume_shares=1_000_000,
            iv30_decimal=0.0,
        )

    with pytest.raises(ValueError, match="low_per_share"):
        DailyBar(
            ticker="TARGET",
            trade_date=date(2024, 1, 2),
            open_per_share=100.0,
            high_per_share=105.0,
            low_per_share=101.0,
            close_per_share=102.0,
            volume_shares=1_000_000,
        )

    with pytest.raises(ValueError, match="high_per_share"):
        DailyBar(
            ticker="TARGET",
            trade_date=date(2024, 1, 2),
            open_per_share=100.0,
            high_per_share=101.0,
            low_per_share=98.0,
            close_per_share=102.0,
            volume_shares=1_000_000,
        )


def test_earnings_report_properties_and_guards() -> None:
    rep = EarningsReport(
        event_id="PEER_A_2024Q1",
        ticker="PEER_A",
        role="peer_primary",
        fiscal_quarter="2024Q1",
        report_date=date(2024, 4, 10),
        session="BMO",
        eps_estimate_per_share=2.0,
        eps_actual_per_share=2.2,
        revenue_estimate_millions=1000.0,
        revenue_actual_millions=1050.0,
        guidance_estimate_millions=1100.0,
        guidance_actual_millions=1155.0,
    )
    assert math.isclose(rep.eps_surprise_decimal, 0.10, rel_tol=1e-12)
    assert rep.revenue_surprise_decimal is not None
    assert math.isclose(rep.revenue_surprise_decimal, 0.05, rel_tol=1e-12)
    assert rep.guidance_surprise_decimal is not None
    assert math.isclose(rep.guidance_surprise_decimal, 0.05, rel_tol=1e-12)

    # Small denominator floor (0.10)
    small_eps = EarningsReport(
        event_id="PEER_B_2024Q1",
        ticker="PEER_B",
        role="peer_secondary",
        fiscal_quarter="2024Q1",
        report_date=date(2024, 4, 10),
        session="BMO",
        eps_estimate_per_share=0.02,
        eps_actual_per_share=0.07,
        revenue_estimate_millions=500.0,
        revenue_actual_millions=500.0,
    )
    assert math.isclose(small_eps.eps_surprise_decimal, 0.50, rel_tol=1e-12)
    assert small_eps.guidance_surprise_decimal is None

    with pytest.raises(ValueError, match="both None or both set"):
        EarningsReport(
            event_id="PEER_B_2024Q1",
            ticker="PEER_B",
            role="peer_secondary",
            fiscal_quarter="2024Q1",
            report_date=date(2024, 4, 10),
            session="BMO",
            eps_estimate_per_share=1.0,
            eps_actual_per_share=1.1,
            revenue_estimate_millions=500.0,
            revenue_actual_millions=510.0,
            guidance_estimate_millions=520.0,
            guidance_actual_millions=None,
        )


def test_historical_event_record_guards() -> None:
    public_peer = EarningsReport(
        event_id="PEER_A_2024Q1",
        ticker="PEER_A",
        role="peer_primary",
        fiscal_quarter="2024Q1",
        report_date=date(2024, 4, 15),
        session="BMO",
        eps_estimate_per_share=2.0,
        eps_actual_per_share=2.1,
        revenue_estimate_millions=1000.0,
        revenue_actual_millions=1020.0,
    )
    rec = HistoricalEventRecord(
        event_id="TARGET_2024Q1",
        ticker="TARGET",
        fiscal_quarter="2024Q1",
        entry_date=date(2024, 4, 15),
        exit_date=date(2024, 4, 16),
        entry_spot_per_share=100.0,
        exit_spot_per_share=110.0,
        peer_reports=(public_peer,),
        entry_implied_move_decimal=0.07,
    )
    assert math.isclose(rec.realized_log_return, math.log(1.10), rel_tol=1e-12)
    assert math.isclose(rec.realized_simple_return, 0.10, rel_tol=1e-12)

    with pytest.raises(ValueError, match="entry_implied_move_decimal"):
        HistoricalEventRecord(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            entry_date=date(2024, 4, 15),
            exit_date=date(2024, 4, 16),
            entry_spot_per_share=100.0,
            exit_spot_per_share=110.0,
            peer_reports=(public_peer,),
            entry_implied_move_decimal=-0.01,
        )

    same_day_amc_peer = EarningsReport(
        event_id="PEER_B_2024Q1",
        ticker="PEER_B",
        role="peer_secondary",
        fiscal_quarter="2024Q1",
        report_date=date(2024, 4, 15),
        session="AMC",
        eps_estimate_per_share=2.0,
        eps_actual_per_share=2.1,
        revenue_estimate_millions=1000.0,
        revenue_actual_millions=1020.0,
    )
    with pytest.raises(ValueError, match="Non-public peer report"):
        HistoricalEventRecord(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            entry_date=date(2024, 4, 15),
            exit_date=date(2024, 4, 16),
            entry_spot_per_share=100.0,
            exit_spot_per_share=110.0,
            peer_reports=(same_day_amc_peer,),
        )


def test_signal_forecast_requires_null_params_and_enforces_domain() -> None:
    # null_scale and null_df are required (no defaults)
    with pytest.raises(TypeError):
        SignalForecast(  # type: ignore[call-arg]
            rv20_annualized_decimal=0.35,
            rv20_sample_count=20,
            weekly_atm_iv_decimal=0.80,
            stretch_rv20=1.2,
            peer_signal_x=0.5,
            nig_mean=0.02,
            nig_scale=0.06,
            nig_df=8.0,
            kappa_n=4.0,
            n_train_events=10,
            p_null=0.3,
        )

    sf = SignalForecast(
        rv20_annualized_decimal=0.35,
        rv20_sample_count=20,
        weekly_atm_iv_decimal=0.80,
        stretch_rv20=1.2,
        peer_signal_x=0.5,
        nig_mean=0.02,
        nig_scale=0.06,
        nig_df=8.0,
        kappa_n=4.0,
        n_train_events=10,
        p_null=0.25,
        null_scale=0.07,
        null_df=6.0,
    )
    assert math.isclose(sf.mixture_mean, 0.75 * 0.02, rel_tol=1e-12)

    with pytest.raises(ValueError, match="p_null"):
        SignalForecast(
            rv20_annualized_decimal=0.35,
            rv20_sample_count=20,
            weekly_atm_iv_decimal=0.80,
            stretch_rv20=1.2,
            peer_signal_x=0.5,
            nig_mean=0.02,
            nig_scale=0.06,
            nig_df=8.0,
            kappa_n=4.0,
            n_train_events=10,
            p_null=1.1,
            null_scale=0.07,
            null_df=6.0,
        )


def test_option_quote_leg_event_context_and_trade_decision_guards() -> None:
    entry_d = date(2024, 4, 17)
    exit_d = date(2024, 4, 18)
    exp_d = date(2024, 4, 19)

    assert is_announcement_public(entry_d, "BMO", entry_d) is True
    assert is_announcement_public(entry_d, "AMC", entry_d) is False
    assert is_announcement_public(entry_d - timedelta(days=1), "AMC", entry_d) is True
    assert is_announcement_public(entry_d + timedelta(days=1), "BMO", entry_d) is False

    entry_bar = DailyBar("TARGET", entry_d, 139.0, 141.0, 138.5, 140.0, 1_000_000, 0.50)
    future_bar = DailyBar("TARGET", exit_d, 145.0, 147.0, 144.0, 146.0, 1_000_000, 0.35)
    entry_quote = OptionQuote(
        ticker="TARGET",
        quote_date=entry_d,
        expiration_date=exp_d,
        snapshot="entry",
        option_type="call",
        strike_per_share=140.0,
        bid_per_share=3.80,
        ask_per_share=4.00,
        iv_decimal=0.85,
        underlying_spot_per_share=140.0,
        dte_calendar=2,
    )
    exit_quote = OptionQuote(
        ticker="TARGET",
        quote_date=entry_d,
        expiration_date=exp_d,
        snapshot="exit",
        option_type="call",
        strike_per_share=140.0,
        bid_per_share=3.80,
        ask_per_share=4.00,
        iv_decimal=0.85,
        underlying_spot_per_share=140.0,
        dte_calendar=2,
    )
    bmo_peer = EarningsReport(
        "PEER_A_2024Q1",
        "PEER_A",
        "peer_primary",
        "2024Q1",
        entry_d,
        "BMO",
        2.0,
        2.2,
        1000.0,
        1050.0,
    )
    amc_peer = EarningsReport(
        "PEER_B_2024Q1",
        "PEER_B",
        "peer_secondary",
        "2024Q1",
        entry_d,
        "AMC",
        2.0,
        2.2,
        1000.0,
        1050.0,
    )
    future_peer = EarningsReport(
        "PEER_C_2024Q1",
        "PEER_C",
        "peer_supplier",
        "2024Q1",
        exit_d,
        "BMO",
        2.0,
        2.2,
        1000.0,
        1050.0,
    )
    self_report = EarningsReport(
        "TARGET_2024Q1",
        "TARGET",
        "target",
        "2024Q1",
        entry_d - timedelta(days=1),
        "BMO",
        2.0,
        2.2,
        1000.0,
        1050.0,
    )
    past_obs = HistoricalEventRecord(
        "TARGET_2023Q4", "TARGET", "2023Q4", date(2024, 1, 17), date(2024, 1, 18), 130.0, 135.0, ()
    )
    future_obs = HistoricalEventRecord(
        "TARGET_2024Q2", "TARGET", "2024Q2", date(2024, 7, 17), date(2024, 7, 18), 150.0, 155.0, ()
    )

    # Valid PIT EventContext
    ctx = EventContext(
        event_id="TARGET_2024Q1",
        ticker="TARGET",
        fiscal_quarter="2024Q1",
        report_date=entry_d,
        report_session="AMC",
        entry_date=entry_d,
        exit_date=exit_d,
        expiration_date=exp_d,
        entry_spot_per_share=140.0,
        entry_iv30_decimal=0.50,
        price_history=(entry_bar,),
        entry_chain=(entry_quote,),
        peer_reports=(bmo_peer,),
        training_observations=(past_obs,),
        cv_mode="pit",
    )
    assert ctx.entry_dte_calendar == 2
    assert ctx.exit_dte_calendar == 1

    # Rejects same-day AMC peer
    with pytest.raises(ValueError, match="Non-public peer report"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar,),
            entry_chain=(entry_quote,),
            peer_reports=(amc_peer,),
            training_observations=(past_obs,),
        )

    # Rejects future peer
    with pytest.raises(ValueError, match="Non-public peer report"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar,),
            entry_chain=(entry_quote,),
            peer_reports=(future_peer,),
            training_observations=(past_obs,),
        )

    # Rejects target self-report
    with pytest.raises(ValueError, match="must not contain target ticker"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar,),
            entry_chain=(entry_quote,),
            peer_reports=(self_report,),
            training_observations=(past_obs,),
        )

    # Rejects "exit" quote in entry_chain
    with pytest.raises(ValueError, match="non-entry snapshot"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar,),
            entry_chain=(exit_quote,),
            peer_reports=(bmo_peer,),
            training_observations=(past_obs,),
        )

    # Rejects future bar in price_history
    with pytest.raises(ValueError, match="Lookahead bar"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar, future_bar),
            entry_chain=(entry_quote,),
            peer_reports=(bmo_peer,),
            training_observations=(past_obs,),
        )

    # Rejects non-causal training under cv_mode="pit"
    with pytest.raises(ValueError, match="Non-causal PIT training"):
        EventContext(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            fiscal_quarter="2024Q1",
            report_date=entry_d,
            report_session="AMC",
            entry_date=entry_d,
            exit_date=exit_d,
            expiration_date=exp_d,
            entry_spot_per_share=140.0,
            entry_iv30_decimal=0.50,
            price_history=(entry_bar,),
            entry_chain=(entry_quote,),
            peer_reports=(bmo_peer,),
            training_observations=(past_obs, future_obs),
            cv_mode="pit",
        )

    # OptionLeg & TradeDecision zero net short calls invariant
    short_call = OptionLeg("call", 145.0, exp_d, -2, 1.80, 2.00, 0.80)
    assert short_call.execution_price_per_share == 1.80
    assert math.isclose(short_call.entry_cashflow_dollars, 360.0)

    with pytest.raises(ValueError, match="Zero net short calls"):
        TradeDecision(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            entry_date=entry_d,
            strategy_name="test",
            structure_name="NAKED_SHORT_CALL",
            quantity_units=2,
            legs=(short_call,),
            entry_debit_dollars=-360.0,
            round_trip_commission_dollars=2.60,
            analytical_max_loss_dollars=5000.0,
            net_call_contracts=-2,
            expected_pnl_dollars=100.0,
            ce_log_wealth_bps=5.0,
        )

    long_call = OptionLeg("call", 145.0, exp_d, 1, 1.80, 2.00, 0.80)
    with pytest.raises(ValueError, match="quantity_units > 0 and non-empty legs"):
        TradeDecision(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            entry_date=entry_d,
            strategy_name="test",
            structure_name="long_strangle",
            quantity_units=0,
            legs=(long_call,),
            entry_debit_dollars=200.0,
            round_trip_commission_dollars=1.30,
            analytical_max_loss_dollars=201.30,
            net_call_contracts=1,
            expected_pnl_dollars=10.0,
            ce_log_wealth_bps=1.0,
        )

    with pytest.raises(ValueError, match="quantity_units > 0 and non-empty legs"):
        TradeDecision(
            event_id="TARGET_2024Q1",
            ticker="TARGET",
            entry_date=entry_d,
            strategy_name="test",
            structure_name="long_strangle",
            quantity_units=1,
            legs=(),
            entry_debit_dollars=0.0,
            round_trip_commission_dollars=0.0,
            analytical_max_loss_dollars=0.0,
            net_call_contracts=0,
            expected_pnl_dollars=0.0,
            ce_log_wealth_bps=0.0,
        )


# ---------------------------------------------------------------------------
# 6. 4-world DGP statistical sanity checks
# ---------------------------------------------------------------------------


def test_dgp_seed_reproducibility() -> None:
    m1 = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=77))
    m2 = generate_market(GeneratorConfig(world="world_a_full", n_quarters=16, seed=77))
    pd.testing.assert_frame_equal(m1.daily_bars, m2.daily_bars)
    pd.testing.assert_frame_equal(m1.earnings, m2.earnings)
    pd.testing.assert_frame_equal(m1.option_chains, m2.option_chains)


@pytest.mark.slow
def test_dgp_four_world_statistical_properties() -> None:
    peer_corrs: dict[WorldName, float] = {}
    recency_corrs: dict[WorldName, float] = {}
    jump_stds: dict[WorldName, float] = {}

    for world in ALL_WORLDS:
        # Check analytical preset invariant
        assert math.isclose(
            WORLD_PRESETS[world].sigma_jump_total, UNCONDITIONAL_JUMP_STD, rel_tol=1e-3
        )

        m = generate_market(GeneratorConfig(world=world, n_quarters=120, seed=123), corrupt=False)

        # Compute target realized log-returns and peer_primary surprise per quarter
        t_chains = m.option_chains.loc[m.option_chains["ticker"] == "TARGET"]
        entry_spots = (
            t_chains.loc[t_chains["snapshot"] == "entry"]
            .groupby("event_id", sort=False)["underlying_spot"]
            .first()
        )
        exit_spots = (
            t_chains.loc[t_chains["snapshot"] == "exit"]
            .groupby("event_id", sort=False)["underlying_spot"]
            .first()
        )
        log_rets = np.log(exit_spots / entry_spots)

        peer_a = m.earnings.loc[m.earnings["ticker"] == "PEER_A"].copy()
        peer_a["eps_surp"] = (peer_a["eps_act"] - peer_a["eps_est"]) / peer_a["eps_est"].abs().clip(
            lower=0.10
        )
        peer_a["target_event_id"] = "TARGET_" + peer_a["fiscal_quarter"]
        peer_series = peer_a.set_index("target_event_id")["eps_surp"].reindex(log_rets.index)

        peer_corrs[world] = float(np.corrcoef(log_rets.to_numpy(), peer_series.to_numpy())[0, 1])
        jump_stds[world] = float(np.std(log_rets.to_numpy(), ddof=1))

        # Compute entry weekly ATM implied move vs previous quarter |log_ret|
        entry_atm_moves: list[float] = []
        for ev_id in log_rets.index:
            sub = t_chains.loc[(t_chains["event_id"] == ev_id) & (t_chains["snapshot"] == "entry")]
            spot = float(sub["underlying_spot"].iloc[0])
            atm_idx = (sub["strike"] - spot).abs().idxmin()
            atm_iv = float(sub.loc[atm_idx, "iv"])
            dte = int(sub.loc[atm_idx, "dte_calendar"])
            entry_atm_moves.append(atm_iv * math.sqrt(dte / 365.0))

        prev_abs = np.abs(log_rets.to_numpy()[:-1])
        curr_imp = np.asarray(entry_atm_moves[1:], dtype=np.float64)
        recency_corrs[world] = float(np.corrcoef(prev_abs, curr_imp)[0, 1])

    # Peer correlation positive in A & C, near-zero in B & D
    assert peer_corrs["world_a_full"] > 0.25
    assert peer_corrs["world_c_fair_vol"] > 0.25
    assert abs(peer_corrs["world_b_broken_peer"]) < 0.20
    assert abs(peer_corrs["world_d_efficient_null"]) < 0.20

    # Weekly IV recency bias positive in A & B, near-zero in C & D
    assert recency_corrs["world_a_full"] > 0.40
    assert recency_corrs["world_b_broken_peer"] > 0.40
    assert abs(recency_corrs["world_c_fair_vol"]) < 0.25
    assert abs(recency_corrs["world_d_efficient_null"]) < 0.25

    # Constant unconditional jump std across all 4 worlds (~0.0684 within finite-sample tolerance)
    for world, std_val in jump_stds.items():
        assert 0.050 <= std_val <= 0.090, f"{world} jump std {std_val:.4f} out of expected range"
