"""Point-in-time event context extraction and signal forecast assembly.

Zero imports from ``src.sim`` or ``research``. Strictly enforces point-in-time
isolation: target exit-chain quotes are consulted solely for ``quote_date``
(never prices, IVs, or spots), and ``pit`` training histories exclude any event
whose ``exit_date > entry_date``.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from datetime import date

from src.models.nig_peer import NIGPrior, fit_nig_posterior, predict_nig_mixture
from src.models.vol_stretch import VolStretchEstimate, compute_vol_stretch
from src.pricing import chain_atm_straddle_implied_move_decimal
from src.schemas import (
    DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
    DEFAULT_MAX_RISK_CAP_DOLLARS,
    CVMode,
    DailyBar,
    EarningsReport,
    EventContext,
    HistoricalEventRecord,
    OptionQuote,
    SignalForecast,
    is_announcement_public,
)

_DEFAULT_NIG_PRIOR: NIGPrior = NIGPrior()


def build_signal_forecast(
    ctx: EventContext,
    *,
    prior: NIGPrior = _DEFAULT_NIG_PRIOR,
    p_null: float = 0.30,
    rv_window: int = 20,
    override_signal_x: float | None = None,
) -> tuple[SignalForecast, VolStretchEstimate]:
    """Build combined ``SignalForecast`` and ``VolStretchEstimate`` strictly point-in-time."""
    vol_est = compute_vol_stretch(ctx, window=rv_window)
    posterior = fit_nig_posterior(ctx.training_observations, prior=prior)
    pred = predict_nig_mixture(
        posterior,
        ctx.peer_reports,
        p_null=p_null,
        override_signal_x=override_signal_x,
    )

    if (
        vol_est.valid
        and vol_est.rv20_annualized_decimal is not None
        and vol_est.stretch_rv20 is not None
    ):
        rv20_ann = vol_est.rv20_annualized_decimal
        stretch = vol_est.stretch_rv20
    else:
        rv20_ann = ctx.entry_iv30_decimal
        fallback_daily_rv = ctx.entry_iv30_decimal / math.sqrt(252.0)
        stretch = max(1e-6, vol_est.implied_move_decimal / fallback_daily_rv)

    forecast = SignalForecast(
        rv20_annualized_decimal=rv20_ann,
        rv20_sample_count=vol_est.rv20_sample_count,
        weekly_atm_iv_decimal=vol_est.weekly_atm_iv_decimal,
        stretch_rv20=stretch,
        peer_signal_x=pred.peer_signal_x,
        nig_mean=pred.nig_mean,
        nig_scale=pred.nig_scale,
        nig_df=pred.nig_df,
        kappa_n=pred.kappa_n,
        n_train_events=pred.n_train_events,
        p_null=pred.p_null,
        null_scale=pred.null_scale,
        null_df=pred.null_df,
        null_mean=pred.null_mean,
    )
    return forecast, vol_est


def _resolve_entry_date(
    report: EarningsReport,
    sorted_dates: list[date],
    bars_by_date: dict[date, DailyBar],
) -> date:
    if report.session == "AMC":
        if report.report_date not in bars_by_date:
            raise ValueError(
                f"AMC event {report.event_id!r} missing daily bar on report_date "
                f"{report.report_date}"
            )
        return report.report_date

    # BMO: entry is the latest trading date strictly before report_date.
    idx = bisect.bisect_left(sorted_dates, report.report_date) - 1
    if idx < 0:
        raise ValueError(
            f"BMO event {report.event_id!r} has no trading day strictly before "
            f"report_date {report.report_date}"
        )
    return sorted_dates[idx]


def _resolve_exit_date_isolated(
    ticker: str,
    entry_date: date,
    expiration_date: date | None,
    option_chains: Sequence[OptionQuote],
    sorted_dates: list[date],
) -> date:
    """Resolve exit date reading ONLY ``quote_date`` from exit chains (never prices/IV/spot)."""
    if expiration_date is not None:
        exit_dates = [
            q.quote_date
            for q in option_chains
            if q.ticker == ticker
            and q.snapshot == "exit"
            and q.expiration_date == expiration_date
            and q.quote_date > entry_date
        ]
        if exit_dates:
            return min(exit_dates)

    idx = bisect.bisect_right(sorted_dates, entry_date)
    if idx >= len(sorted_dates):
        raise ValueError(
            f"No exit date found after entry_date {entry_date} for ticker {ticker!r}"
        )
    return sorted_dates[idx]


def build_event_context(
    daily_bars: Sequence[DailyBar],
    earnings: Sequence[EarningsReport],
    option_chains: Sequence[OptionQuote],
    *,
    target_event_id: str,
    cv_mode: CVMode = "pit",
    risk_free_rate_decimal: float = 0.045,
    bankroll_dollars: float = 100_000.0,
    max_risk_cap_dollars: float = DEFAULT_MAX_RISK_CAP_DOLLARS,
    commission_per_contract_dollars: float = DEFAULT_COMMISSION_PER_CONTRACT_DOLLARS,
) -> EventContext:
    """Extract a strictly point-in-time ``EventContext`` for ``target_event_id``."""
    if cv_mode not in ("pit", "loo", "full_in_sample"):
        raise ValueError(
            f"cv_mode must be 'pit', 'loo', or 'full_in_sample', got {cv_mode!r}"
        )

    matching_targets = [
        r for r in earnings if r.event_id == target_event_id and r.role == "target"
    ]
    if len(matching_targets) == 0:
        raise ValueError(f"Target earnings event {target_event_id!r} not found")
    if len(matching_targets) > 1:
        raise ValueError(f"Duplicate target earnings event_id {target_event_id!r}")
    target = matching_targets[0]

    target_bars_sorted = sorted(
        (bar for bar in daily_bars if bar.ticker == target.ticker),
        key=lambda b: b.trade_date,
    )
    if not target_bars_sorted:
        raise ValueError(f"No daily bars found for target ticker {target.ticker!r}")

    bars_by_date: dict[date, DailyBar] = {}
    sorted_dates: list[date] = []
    for bar in target_bars_sorted:
        if bar.trade_date in bars_by_date:
            raise ValueError(
                f"Duplicate daily bar for ticker {target.ticker!r} on {bar.trade_date}"
            )
        bars_by_date[bar.trade_date] = bar
        sorted_dates.append(bar.trade_date)

    entry_date = _resolve_entry_date(target, sorted_dates, bars_by_date)

    entry_chain = tuple(
        q
        for q in option_chains
        if q.ticker == target.ticker
        and q.snapshot == "entry"
        and q.quote_date == entry_date
    )
    if not entry_chain:
        raise ValueError(
            f"No entry option chain found for target {target.ticker!r} on {entry_date}"
        )
    expiration_date = entry_chain[0].expiration_date

    # Exit-chain read isolation: consult ONLY quote_date on target exit rows.
    exit_date = _resolve_exit_date_isolated(
        target.ticker,
        entry_date,
        expiration_date,
        option_chains,
        sorted_dates,
    )

    price_history = tuple(bar for bar in target_bars_sorted if bar.trade_date <= entry_date)
    if not price_history or price_history[-1].trade_date != entry_date:
        raise ValueError(
            f"Missing entry_date bar ({entry_date}) in price_history for {target.ticker!r}"
        )
    entry_bar = price_history[-1]
    if entry_bar.iv30_decimal is None:
        raise ValueError(
            f"entry_bar on {entry_date} for {target.ticker!r} has iv30_decimal=None"
        )
    entry_spot_per_share = entry_bar.close_per_share
    entry_iv30_decimal = entry_bar.iv30_decimal

    peer_reports = tuple(
        r
        for r in earnings
        if r.fiscal_quarter == target.fiscal_quarter
        and r.ticker != target.ticker
        and is_announcement_public(r.report_date, r.session, entry_date)
    )

    # Index entry chains by (ticker, quote_date) for historical implied move lookup
    entry_chains_by_date: dict[date, list[OptionQuote]] = {}
    for q in option_chains:
        if q.ticker == target.ticker and q.snapshot == "entry":
            entry_chains_by_date.setdefault(q.quote_date, []).append(q)

    training_list: list[HistoricalEventRecord] = []
    for hist in earnings:
        if hist.role != "target" or hist.ticker != target.ticker:
            continue
        if cv_mode == "pit" and hist.event_id == target_event_id:
            continue
        if cv_mode == "loo" and hist.event_id == target_event_id:
            continue

        hist_entry_date = _resolve_entry_date(hist, sorted_dates, bars_by_date)
        if cv_mode == "pit" and hist_entry_date >= entry_date:
            continue
        if cv_mode == "loo" and hist_entry_date == entry_date:
            continue

        hist_entry_chain = entry_chains_by_date.get(hist_entry_date, [])
        hist_exp = hist_entry_chain[0].expiration_date if hist_entry_chain else None
        hist_exit_date = _resolve_exit_date_isolated(
            hist.ticker,
            hist_entry_date,
            hist_exp,
            option_chains,
            sorted_dates,
        )

        if cv_mode == "pit" and hist_exit_date > entry_date:
            continue

        if hist_exit_date not in bars_by_date:
            raise ValueError(
                f"Historical event {hist.event_id!r} missing daily bar on exit_date "
                f"{hist_exit_date}"
            )
        hist_entry_spot = bars_by_date[hist_entry_date].close_per_share
        hist_exit_spot = bars_by_date[hist_exit_date].close_per_share

        hist_peers = tuple(
            r
            for r in earnings
            if r.fiscal_quarter == hist.fiscal_quarter
            and r.ticker != hist.ticker
            and is_announcement_public(r.report_date, r.session, hist_entry_date)
        )

        hist_implied_move: float | None = None
        if hist_entry_chain:
            try:
                hist_implied_move = chain_atm_straddle_implied_move_decimal(
                    hist_entry_chain,
                    hist_entry_spot,
                )
            except ValueError:
                hist_implied_move = None

        training_list.append(
            HistoricalEventRecord(
                event_id=hist.event_id,
                ticker=hist.ticker,
                fiscal_quarter=hist.fiscal_quarter,
                entry_date=hist_entry_date,
                exit_date=hist_exit_date,
                entry_spot_per_share=hist_entry_spot,
                exit_spot_per_share=hist_exit_spot,
                peer_reports=hist_peers,
                entry_implied_move_decimal=hist_implied_move,
            )
        )

    training_list.sort(key=lambda obs: (obs.entry_date, obs.event_id))

    return EventContext(
        event_id=target.event_id,
        ticker=target.ticker,
        fiscal_quarter=target.fiscal_quarter,
        report_date=target.report_date,
        report_session=target.session,
        entry_date=entry_date,
        exit_date=exit_date,
        expiration_date=expiration_date,
        entry_spot_per_share=entry_spot_per_share,
        entry_iv30_decimal=entry_iv30_decimal,
        price_history=price_history,
        entry_chain=entry_chain,
        peer_reports=peer_reports,
        training_observations=tuple(training_list),
        risk_free_rate_decimal=risk_free_rate_decimal,
        bankroll_dollars=bankroll_dollars,
        max_risk_cap_dollars=max_risk_cap_dollars,
        commission_per_contract_dollars=commission_per_contract_dollars,
        cv_mode=cv_mode,
    )
